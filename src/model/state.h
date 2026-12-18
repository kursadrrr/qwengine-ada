#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state and verify records, the QSA
// paged KV caches and indexer state (12 main layers + the MTP layer), and the PLE conv state.
#include "core/arena.h"
#include "core/host_memory.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache = 10;

struct StateOptions {
  int32_t max_context = 131072;  // tokens (rounded up to whole 64-token pages)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  int32_t loop_passes = 1;       // recurrent core passes (1 = no looping)
  int32_t loop_core_start = 12;  // inclusive
  int32_t loop_core_end = 28;    // exclusive
  bool kv_on_host = false;       // QWENGINE_KV_HOST=1 / --kv-host: 2 MiB hugepage mapped host QSA KV
  int32_t kv_vram_tokens = 0;    // when kv_on_host && >0: keep 0..N-1 in fast VRAM, spill >=N to host hugepages
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [16][128]
  int32_t* ring_mrope = nullptr;        // [16][3] (t, h, w) MRoPE coords for raw-key ring slots
  __nv_bfloat16* block_keys = nullptr;  // [capacity / 4][128]
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  // Every KV plane and indexer block-key array (address order).
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by the caller;
  // null allocates them.
  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  // New sequence: zeroes everything outside position_regions (those are written before they
  // are read, and their tails may hold elastic expert slots). GDN step control: source =
  // destination = slot 0.
  void reset(cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t kv_host_bytes() const noexcept { return kv_host_bytes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }

  // GDN: one state pool + verify record buffer per recurrent loop pass (source == destination).
  [[nodiscard]] int32_t num_loop_passes() const noexcept { return loop_passes_; }
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool(int32_t pass = 0) const {
    return gdn_pools_.at(std::size_t(pass));
  }
  [[nodiscard]] const kernels::GdnRecords& gdn_records(int32_t pass = 0) const {
    return gdn_records_.at(std::size_t(pass));
  }
  [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t pass = 0) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t pass = 0) const;

  [[nodiscard]] int32_t qsa_cache_index(int32_t layer, int32_t pass = 0) const;
  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }

  // PLE conv state bf16 [9][10240] (oldest first).
  [[nodiscard]] __nv_bfloat16* ple_conv_state() const noexcept { return ple_state_; }

  // DFlash2 sliding-window KV ring buffers (BF16 [ring_cap][256] per layer).
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer) const {
    return dflash_k_.at(std::size_t(layer));
  }
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer) const {
    return dflash_v_.at(std::size_t(layer));
  }

  // Raw device regions for session snapshots: (pointer, bytes) of everything that is not
  // position-addressed (GDN state image, PLE state, indexer rings, DFlash2 KV ring).
  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions() const;

  // Non-position state copy/restore (GDN + PLE + indexer rings + DFlash2 ring, ~62-65 MiB).
  // Supports both DeviceToDevice (~0.08 ms on A100) and DeviceToHost/HostToDevice (pinned RAM).
  [[nodiscard]] std::size_t non_pos_snapshot_bytes() const;
  void copy_non_pos_state(void* dst, cudaMemcpyKind kind, cudaStream_t stream) const;
  void restore_non_pos_state(const void* src, cudaMemcpyKind kind, cudaStream_t stream);

  // Position-addressed KV/indexer prefix copy/restore for positions [0, position) rounded to 64-tok pages.
  [[nodiscard]] std::size_t position_prefix_bytes(int32_t position) const;
  void copy_position_prefix(int32_t position, void* dst, cudaMemcpyKind kind,
                            cudaStream_t stream) const;
  void restore_position_prefix(int32_t position, const void* src, cudaMemcpyKind kind,
                               cudaStream_t stream);

 private:
  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t loop_passes_ = 1;
  int32_t base_qsa_caches_ = kQsaCaches;
  int32_t core_qsa_first_ = 0;
  int32_t core_qsa_count_ = 0;
  int32_t num_qsa_caches_ = kQsaCaches;
  DeviceBuffer buffer_;  // when the state owns its memory
  HostRegion kv_host_region_;        // 2 MiB hugepage CUDA-mapped QSA KV (512x fewer PCIe TLB misses!)
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::size_t kv_host_bytes_ = 0;
  std::vector<kernels::GdnStatePool> gdn_pools_;
  std::vector<kernels::GdnRecords> gdn_records_;
  kernels::GdnStepControl* gdn_control_ = nullptr;
  std::vector<QsaLayerState> qsa_;
  __nv_bfloat16* ple_state_ = nullptr;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_ring_bytes_ = 0;
  std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
