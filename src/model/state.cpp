#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  int32_t loop_passes = 1;
  int32_t base_qsa = kQsaCaches;
  int32_t core_qsa_first = 0;
  int32_t core_qsa_count = 0;
  int32_t num_qsa = kQsaCaches;
  std::vector<std::size_t> gdn_pools, gdn_records;
  std::size_t gdn_control = 0;
  std::vector<std::size_t> kv, host_kv, indexer;
  int32_t vram_cap = 0, host_cap = 0;
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t gdn_pool_bytes = 0, gdn_rec_bytes = 0, kv_bytes = 0, host_kv_bytes = 0, indexer_bytes = 0, kv_host_total = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  if (o.loop_passes < 1 || o.loop_passes > 8) {
    throw std::invalid_argument("loop_passes must be in [1, 8]");
  }
  Layout l;
  l.loop_passes = o.loop_passes;
  l.base_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  if (l.loop_passes > 1) {
    if (o.loop_core_start <= dims::kPleLayer || o.loop_core_start >= o.loop_core_end ||
        o.loop_core_end > dims::kLayers) {
      throw std::invalid_argument("invalid loop core range in StateOptions");
    }
    int32_t first_q = -1;
    int32_t count_q = 0;
    for (int32_t lid = o.loop_core_start; lid < o.loop_core_end; ++lid) {
      if (dims::is_qsa_layer(lid)) {
        if (first_q < 0) first_q = dims::qsa_index(lid);
        ++count_q;
      }
    }
    l.core_qsa_first = first_q < 0 ? 0 : first_q;
    l.core_qsa_count = count_q;
  }
  l.num_qsa = l.base_qsa + (l.loop_passes - 1) * l.core_qsa_count;
  l.gdn_pools.resize(std::size_t(l.loop_passes));
  l.gdn_records.resize(std::size_t(l.loop_passes));
  l.kv.resize(std::size_t(l.num_qsa));
  l.host_kv.resize(std::size_t(l.num_qsa));
  l.indexer.resize(std::size_t(l.num_qsa));

  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_rec_bytes = kernels::gdn_records_bytes();
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    l.gdn_pools[std::size_t(p)] = off;   off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records[std::size_t(p)] = off; off = align_up(off + l.gdn_rec_bytes);
  }
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  if (o.kv_on_host) {
    l.vram_cap = (o.kv_vram_tokens > 0) ? std::min(cap, round_capacity(o.kv_vram_tokens)) : 0;
    l.host_cap = cap - l.vram_cap;
  } else {
    l.vram_cap = cap;
    l.host_cap = 0;
  }
  l.kv_bytes      = l.vram_cap > 0 ? kernels::qsa_kv_layer_bytes(o.kv_format, l.vram_cap) : 0;
  l.host_kv_bytes = l.host_cap > 0 ? kernels::qsa_kv_layer_bytes(o.kv_format, l.host_cap) : 0;
  l.indexer_bytes = kernels::indexer_state_bytes(cap);
  std::size_t hoff = 0;
  for (int i = 0; i < l.num_qsa; ++i) {
    if (l.kv_bytes > 0) {
      l.kv[std::size_t(i)] = off;      off = align_up(off + l.kv_bytes);
    }
    if (l.host_kv_bytes > 0) {
      l.host_kv[std::size_t(i)] = hoff; hoff = align_up(hoff + l.host_kv_bytes);
    }
    l.indexer[std::size_t(i)] = off; off = align_up(off + l.indexer_bytes);
  }
  l.kv_host_total = hoff;
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = l.vram_cap > 0 ? kernels::qsa_kv_planes(options.kv_format, l.vram_cap)
                                     : std::array<kernels::QsaKvPlane, 4>{};
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    if (l.vram_cap > 0) {
      for (const auto& p : planes)
        if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(l.vram_cap)});
    }
    // Block keys: one 128-wide bf16 row per 4 tokens, after the 16-entry raw-key ring + 256 B ring_mrope.
    const std::size_t keys = std::size_t(cap / 4) * 128 * 2;
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2 + 256), keys, keys / std::size_t(cap)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  loop_passes_ = l.loop_passes;
  base_qsa_caches_ = l.base_qsa;
  core_qsa_first_ = l.core_qsa_first;
  core_qsa_count_ = l.core_qsa_count;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pools_.resize(std::size_t(l.loop_passes));
  gdn_records_.resize(std::size_t(l.loop_passes));
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    gdn_pools_[std::size_t(p)] =
        kernels::gdn_state_pool_bind(base + l.gdn_pools[std::size_t(p)], l.gdn_pool_bytes, 1);
    gdn_records_[std::size_t(p)] =
        kernels::gdn_records_bind(base + l.gdn_records[std::size_t(p)], l.gdn_rec_bytes);
  }
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  unsigned char* host_kv_base = nullptr;
  if (l.kv_host_total > 0) {
    kv_host_region_ = HostRegion(l.kv_host_total);
    if (!kv_host_region_.register_with_cuda() || kv_host_region_.device_ptr() == nullptr) {
      throw std::runtime_error("ModelState: failed to register 2 MiB hugepage host KV with CUDA");
    }
    kv_host_bytes_ = kv_host_region_.size();
    host_kv_base = static_cast<unsigned char*>(kv_host_region_.device_ptr());
  }
  qsa_.resize(std::size_t(l.num_qsa));
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    if (l.vram_cap > 0 && l.host_cap > 0) {
      q.kv = kernels::qsa_kv_cache_tiered_view(
          options.kv_format, base + l.kv[std::size_t(i)], l.vram_cap,
          host_kv_base + l.host_kv[std::size_t(i)], capacity_);
    } else if (l.host_cap > 0) {
      q.kv = kernels::qsa_kv_cache_tiered_view(
          options.kv_format, nullptr, 0,
          host_kv_base + l.host_kv[std::size_t(i)], capacity_);
    } else {
      q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_);
    }
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.ring_mrope = reinterpret_cast<int32_t*>(ix + align_up(16 * 128 * 2));
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2 + 256));
    if (align_up(16 * 128 * 2 + 256) + std::size_t(capacity_ / 4) * 128 * 2 > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_recurrent_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_conv_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
  const int32_t qidx = dims::qsa_index(layer);
  if (pass == 0) return qidx;
  if (pass < 0 || pass >= loop_passes_ || layer < options_.loop_core_start ||
      layer >= options_.loop_core_end || !dims::is_qsa_layer(layer)) {
    throw std::out_of_range("qsa_cache_index: invalid layer/pass");
  }
  return base_qsa_caches_ + (pass - 1) * core_qsa_count_ + (qidx - core_qsa_first_);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(2 * loop_passes_ + 1 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  for (int32_t p = 0; p < loop_passes_; ++p) {
    r.push_back({gdn_pools_[std::size_t(p)].recurrent, kernels::gdn_state_slot_recurrent_bytes()});
    r.push_back({gdn_pools_[std::size_t(p)].conv, kernels::gdn_state_slot_conv_bytes()});
  }
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, align_up(16 * 128 * 2 + 256)});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  return r;
}

std::size_t ModelState::non_pos_snapshot_bytes() const {
  std::size_t total = 0;
  for (const auto& r : snapshot_regions()) total += align_up(r.bytes);
  return total;
}

void ModelState::copy_non_pos_state(void* dst, cudaMemcpyKind kind, cudaStream_t stream) const {
  auto* out = static_cast<unsigned char*>(dst);
  for (const auto& r : snapshot_regions()) {
    CUDA_CHECK(cudaMemcpyAsync(out, r.data, r.bytes, kind, stream));
    out += align_up(r.bytes);
  }
}

void ModelState::restore_non_pos_state(const void* src, cudaMemcpyKind kind, cudaStream_t stream) {
  const auto* in = static_cast<const unsigned char*>(src);
  for (const auto& r : snapshot_regions()) {
    CUDA_CHECK(cudaMemcpyAsync(r.data, in, r.bytes, kind, stream));
    in += align_up(r.bytes);
  }
}

std::size_t ModelState::position_prefix_bytes(int32_t position) const {
  if (position <= 0) return 0;
  const int32_t pos = std::min(position, capacity_);
  const std::size_t pages =
      static_cast<std::size_t>((pos + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens);
  const std::size_t aligned_tokens = pages * static_cast<std::size_t>(kernels::kQsaKvPageTokens);
  std::size_t total = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    const std::size_t nb = std::min(r.bytes, aligned_tokens * r.bytes_per_token);
    total += align_up(nb);
  }
  if (kv_host_bytes_ > 0) {
    const Layout l = layout(options_);
    if (l.host_cap > 0 && aligned_tokens > static_cast<std::size_t>(l.vram_cap)) {
      const std::size_t host_tokens = std::min(
          static_cast<std::size_t>(l.host_cap),
          aligned_tokens - static_cast<std::size_t>(l.vram_cap));
      const auto hplanes = kernels::qsa_kv_planes(options_.kv_format, l.host_cap);
      for (int i = 0; i < l.num_qsa; ++i) {
        for (const auto& p : hplanes) {
          if (p.bytes == 0) continue;
          const std::size_t bpt = p.bytes / static_cast<std::size_t>(l.host_cap);
          const std::size_t nb  = std::min(p.bytes, host_tokens * bpt);
          total += align_up(nb);
        }
      }
    }
  }
  return total;
}

void ModelState::copy_position_prefix(int32_t position, void* dst, cudaMemcpyKind kind,
                                      cudaStream_t stream) const {
  if (position <= 0) return;
  const int32_t pos = std::min(position, capacity_);
  const std::size_t pages =
      static_cast<std::size_t>((pos + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens);
  const std::size_t aligned_tokens = pages * static_cast<std::size_t>(kernels::kQsaKvPageTokens);
  auto* out = static_cast<unsigned char*>(dst);
  for (const PositionRegion& r : position_regions(options_)) {
    const std::size_t nb = std::min(r.bytes, aligned_tokens * r.bytes_per_token);
    if (nb > 0) CUDA_CHECK(cudaMemcpyAsync(out, base_ + r.offset, nb, kind, stream));
    out += align_up(nb);
  }
  if (kv_host_bytes_ > 0) {
    const Layout l = layout(options_);
    if (l.host_cap > 0 && aligned_tokens > static_cast<std::size_t>(l.vram_cap)) {
      const std::size_t host_tokens = std::min(
          static_cast<std::size_t>(l.host_cap),
          aligned_tokens - static_cast<std::size_t>(l.vram_cap));
      const auto hplanes = kernels::qsa_kv_planes(options_.kv_format, l.host_cap);
      const auto* hbase  = reinterpret_cast<const unsigned char*>(kv_host_region_.data());
      const cudaMemcpyKind host_kind =
          (kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyHostToDevice)
              ? cudaMemcpyHostToDevice
              : cudaMemcpyHostToHost;
      for (int i = 0; i < l.num_qsa; ++i) {
        for (const auto& p : hplanes) {
          if (p.bytes == 0) continue;
          const std::size_t bpt = p.bytes / static_cast<std::size_t>(l.host_cap);
          const std::size_t nb  = std::min(p.bytes, host_tokens * bpt);
          if (nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(out, hbase + l.host_kv[std::size_t(i)] + p.offset, nb,
                                       host_kind, stream));
          }
          out += align_up(nb);
        }
      }
    }
  }
}

void ModelState::restore_position_prefix(int32_t position, const void* src, cudaMemcpyKind kind,
                                         cudaStream_t stream) {
  if (position <= 0) return;
  const int32_t pos = std::min(position, capacity_);
  const std::size_t pages =
      static_cast<std::size_t>((pos + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens);
  const std::size_t aligned_tokens = pages * static_cast<std::size_t>(kernels::kQsaKvPageTokens);
  const auto* in = static_cast<const unsigned char*>(src);
  for (const PositionRegion& r : position_regions(options_)) {
    const std::size_t nb = std::min(r.bytes, aligned_tokens * r.bytes_per_token);
    if (nb > 0) CUDA_CHECK(cudaMemcpyAsync(base_ + r.offset, in, nb, kind, stream));
    in += align_up(nb);
  }
  if (kv_host_bytes_ > 0) {
    const Layout l = layout(options_);
    if (l.host_cap > 0 && aligned_tokens > static_cast<std::size_t>(l.vram_cap)) {
      const std::size_t host_tokens = std::min(
          static_cast<std::size_t>(l.host_cap),
          aligned_tokens - static_cast<std::size_t>(l.vram_cap));
      const auto hplanes = kernels::qsa_kv_planes(options_.kv_format, l.host_cap);
      auto* hbase        = reinterpret_cast<unsigned char*>(kv_host_region_.data());
      const cudaMemcpyKind host_kind =
          (kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyDeviceToHost)
              ? cudaMemcpyDeviceToHost
              : cudaMemcpyHostToHost;
      for (int i = 0; i < l.num_qsa; ++i) {
        for (const auto& p : hplanes) {
          if (p.bytes == 0) continue;
          const std::size_t bpt = p.bytes / static_cast<std::size_t>(l.host_cap);
          const std::size_t nb  = std::min(p.bytes, host_tokens * bpt);
          if (nb > 0) {
            CUDA_CHECK(cudaMemcpyAsync(hbase + l.host_kv[std::size_t(i)] + p.offset, in, nb,
                                       host_kind, stream));
          }
          in += align_up(nb);
        }
      }
    }
  }
}

}  // namespace qwengine::model
