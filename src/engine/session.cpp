#include "engine/session.h"

#include "model/runtime.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>

namespace qwengine::engine {

std::size_t common_prefix(std::span<const std::int32_t> a,
                          std::span<const std::int32_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i       = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                           std::size_t lcp, std::size_t prompt_len) {
    if (lcp == 0 || prompt_len == 0) return std::nullopt;
    const std::size_t limit = std::min(lcp - 1, prompt_len - 1);
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int32_t p = positions[i];
        if (p <= 0 || static_cast<std::size_t>(p) > limit) continue;
        if (!best || p > positions[*best]) best = i;
    }
    return best;
}

std::int32_t SessionStore::restore_best(model::ModelRuntime& rt, std::size_t lcp,
                                        std::size_t prompt_len) {
    std::vector<std::int32_t> positions;
    positions.reserve(entries_.size());
    for (const Entry& e : entries_) positions.push_back(e.position);
    const auto index = select_snapshot(positions, lcp, prompt_len);
    if (!index) return 0;
    Entry& entry   = entries_[*index];
    entry.last_use = ++clock_;
    rt.restore_from(entry.buffer->data(), entry.position, entry.history, entry.rope_delta);
    return entry.position;
}

bool SessionStore::take(model::ModelRuntime& rt) {
    if (slots_ == 0) return false;
    const std::int32_t position = rt.position();
    if (position <= 0) return false;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.position == position) target = &e;
    }
    if (target == nullptr) {
        if (entries_.size() < slots_) {
            std::unique_ptr<PinnedHostBuffer> buffer;
            if (!free_.empty()) {
                buffer = std::move(free_.back());
                free_.pop_back();
            } else {
                try {
                    buffer = std::make_unique<PinnedHostBuffer>(rt.snapshot_bytes());
                } catch (const std::exception& error) {
                    spdlog::warn("session snapshot buffer allocation failed: {}", error.what());
                    return false;
                }
            }
            entries_.push_back(Entry{.buffer = std::move(buffer)});
            target = &entries_.back();
        } else {
            target = &*std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) {
                                            return a.last_use < b.last_use;
                                        });
        }
    }
    rt.snapshot_to(target->buffer->data());
    target->position   = position;
    target->rope_delta = rt.rope_delta();
    target->history    = rt.ngram_history();
    target->last_use   = ++clock_;
    return true;
}

void SessionStore::drop_above(std::int32_t position) {
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->position > position) {
            free_.push_back(std::move(it->buffer));
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

std::optional<std::int32_t> SessionStore::newest_position() const noexcept {
    std::optional<std::int32_t> best;
    for (const Entry& e : entries_) {
        if (!best || e.position > *best) best = e.position;
    }
    return best;
}

std::size_t SessionStore::pinned_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const Entry& e : entries_) bytes += e.buffer->size();
    for (const auto& b : free_) bytes += b->size();
    return bytes;
}

// ---------------------------------------------------------------------------------------------
// NamedSnapshotStore

StateSnapshotInfo NamedSnapshotStore::save(model::ModelRuntime& rt,
                                           std::span<const std::int32_t> seq_tokens,
                                           std::string id) {
    const std::int32_t position = rt.position();
    if (position <= 0) {
        throw std::invalid_argument("cannot create state snapshot at position 0");
    }
    if (max_slots_ == 0) {
        throw std::logic_error("state snapshot store has zero capacity");
    }
    if (static_cast<std::size_t>(position) > seq_tokens.size()) {
        throw std::logic_error("state snapshot position exceeds tracked token sequence");
    }
    const bool id_was_auto = id.empty();
    if (id_was_auto) {
        id = "snap_" + std::to_string(next_id_);
    }
    const auto t0 = std::chrono::steady_clock::now();

    const std::size_t non_pos_bytes = rt.snapshot_bytes();
    const std::size_t x_last_bytes  = model::ModelRuntime::last_hidden_bytes();
    const bool want_pos_kv          = (position <= kMaxSavedKvTokens);
    const std::size_t pos_kv_bytes  = want_pos_kv ? rt.position_prefix_bytes(position) : 0;
    const std::size_t total_need    = non_pos_bytes + x_last_bytes + pos_kv_bytes;

    // Build into a local candidate first so any allocation or copy failure leaves entries_ intact.
    Entry candidate;

    // Prefer GPU VRAM when >= 1.5 GiB headroom remains after allocation (~0.08 ms D2D restore);
    // otherwise fall back seamlessly to pinned host RAM (~2.5 ms H2D restore, zero VRAM OOM risk).
    std::size_t free_vram = 0, total_vram = 0;
    bool use_vram = false;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        constexpr std::size_t kVramSafetyReserve = 1536ull << 20;  // 1.5 GiB headroom
        use_vram = (free_vram >= total_need + kVramSafetyReserve);
    }

    if (use_vram) {
        try {
            candidate.dev_non_pos = DeviceBuffer(non_pos_bytes);
            candidate.dev_x_last  = DeviceBuffer(x_last_bytes);
            if (want_pos_kv && pos_kv_bytes > 0) {
                candidate.dev_pos_kv = DeviceBuffer(pos_kv_bytes);
            }
            candidate.on_device = true;
        } catch (const std::exception&) {
            candidate.dev_non_pos = DeviceBuffer{};
            candidate.dev_x_last  = DeviceBuffer{};
            candidate.dev_pos_kv  = DeviceBuffer{};
            use_vram              = false;
        }
    }
    if (!use_vram) {
        candidate.host_non_pos = std::make_unique<PinnedHostBuffer>(non_pos_bytes);
        candidate.host_x_last  = std::make_unique<PinnedHostBuffer>(x_last_bytes);
        if (want_pos_kv && pos_kv_bytes > 0) {
            candidate.host_pos_kv = std::make_unique<PinnedHostBuffer>(pos_kv_bytes);
        }
        candidate.on_device = false;
    }

    if (candidate.on_device) {
        rt.snapshot_to_device(candidate.dev_non_pos.p);
        candidate.has_x_last =
            rt.save_last_hidden_to(candidate.dev_x_last.p, /*dst_on_device=*/true);
        if (want_pos_kv && pos_kv_bytes > 0) {
            rt.snapshot_position_prefix_to(candidate.dev_pos_kv.p, position,
                                           /*dst_on_device=*/true);
        }
    } else {
        rt.snapshot_to(candidate.host_non_pos->data());
        candidate.has_x_last =
            rt.save_last_hidden_to(candidate.host_x_last->data(), /*dst_on_device=*/false);
        if (want_pos_kv && pos_kv_bytes > 0) {
            rt.snapshot_position_prefix_to(candidate.host_pos_kv->data(), position,
                                           /*dst_on_device=*/false);
        }
    }

    candidate.id            = std::move(id);
    candidate.position      = position;
    candidate.rope_delta    = rt.rope_delta();
    candidate.history       = rt.ngram_history();
    candidate.moe_routing   = rt.moe_routing();
    candidate.tokens.assign(seq_tokens.begin(), seq_tokens.begin() + std::ptrdiff_t(position));
    candidate.has_pos_kv    = want_pos_kv && pos_kv_bytes > 0;
    candidate.non_pos_bytes = non_pos_bytes;
    candidate.pos_kv_bytes  = pos_kv_bytes;
    candidate.last_use      = ++clock_;

    const double snap_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    StateSnapshotInfo info;
    info.snapshot_id    = candidate.id;
    info.position       = candidate.position;
    info.storage        = candidate.on_device ? "vram" : "pinned_ram";
    info.snapshot_bytes =
        candidate.non_pos_bytes + (candidate.has_pos_kv ? candidate.pos_kv_bytes : 0);
    info.snapshot_ms    = snap_ms;

    // Commit into entries_ only after all allocations and device/host copies succeeded.
    if (id_was_auto) ++next_id_;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.id == candidate.id) {
            target = &e;
            break;
        }
    }
    if (target != nullptr) {
        *target = std::move(candidate);
    } else if (entries_.size() < max_slots_) {
        entries_.push_back(std::move(candidate));
    } else {
        auto lru = std::min_element(entries_.begin(), entries_.end(),
                                    [](const Entry& a, const Entry& b) {
                                        return a.last_use < b.last_use;
                                    });
        *lru = std::move(candidate);
    }
    return info;
}

NamedSnapshotStore::RestoreOutcome
NamedSnapshotStore::restore(model::ModelRuntime& rt, std::string_view id,
                            std::span<const std::int32_t> current_kv_seq) {
    RestoreOutcome out;
    Entry* target = nullptr;
    for (Entry& e : entries_) {
        if (e.id == id) {
            target = &e;
            break;
        }
    }
    if (target == nullptr) return out;
    out.found    = true;
    out.position = target->position;
    out.entry    = target;
    target->last_use = ++clock_;

    if (target->moe_routing != rt.moe_routing()) {
        out.kv_intact = false;
        return out;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Bound to tokens actually committed into KV (exclude any unprocessed pending anchor in seq_).
    const std::size_t valid_kv_len = std::min(
        current_kv_seq.size(),
        static_cast<std::size_t>(std::max<std::int32_t>(0, rt.position())));
    const std::size_t lcp =
        common_prefix(current_kv_seq.first(valid_kv_len), target->tokens);
    const bool kv_already_valid = (lcp >= static_cast<std::size_t>(target->position));

    if (!kv_already_valid && !target->has_pos_kv) {
        out.kv_intact = false;
        return out;
    }

    if (target->on_device) {
        rt.restore_from_device(target->dev_non_pos.p, target->position, target->history,
                               target->rope_delta);
        if (!kv_already_valid && target->has_pos_kv) {
            rt.restore_position_prefix_from(target->dev_pos_kv.p, target->position,
                                            /*src_on_device=*/true);
        }
        if (target->has_x_last) {
            rt.restore_last_hidden_from(target->dev_x_last.p, /*src_on_device=*/true);
        }
    } else {
        rt.restore_from(target->host_non_pos->data(), target->position, target->history,
                        target->rope_delta);
        if (!kv_already_valid && target->has_pos_kv) {
            rt.restore_position_prefix_from(target->host_pos_kv->data(), target->position,
                                            /*src_on_device=*/false);
        }
        if (target->has_x_last) {
            rt.restore_last_hidden_from(target->host_x_last->data(), /*src_on_device=*/false);
        }
    }
    out.kv_intact  = true;
    out.has_x_last = target->has_x_last;
    out.restore_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

const NamedSnapshotStore::Entry* NamedSnapshotStore::find(std::string_view id) const noexcept {
    for (const Entry& e : entries_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

std::vector<StateSnapshotInfo> NamedSnapshotStore::list() const {
    std::vector<StateSnapshotInfo> out;
    out.reserve(entries_.size());
    for (const Entry& e : entries_) {
        StateSnapshotInfo info;
        info.snapshot_id    = e.id;
        info.position       = e.position;
        info.storage        = e.on_device ? "vram" : "pinned_ram";
        info.snapshot_bytes = e.non_pos_bytes + (e.has_pos_kv ? e.pos_kv_bytes : 0);
        out.push_back(std::move(info));
    }
    return out;
}

bool NamedSnapshotStore::erase(std::string_view id) {
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->id == id) {
            entries_.erase(it);
            return true;
        }
    }
    return false;
}

void NamedSnapshotStore::clear() { entries_.clear(); }

} // namespace qwengine::engine
