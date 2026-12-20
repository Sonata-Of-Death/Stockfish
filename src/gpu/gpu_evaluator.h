/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef GPU_EVALUATOR_H_INCLUDED
#define GPU_EVALUATOR_H_INCLUDED

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "../nnue/nnue_architecture.h"
#include "../types.h"
#include "cuda_common.h"
#include "cuda_nnue.h"
#include "gpu_eval_cache.h"

namespace Stockfish {
class Position;
namespace Eval::NNUE {
class Network;
}
}  // namespace Stockfish

namespace Stockfish::GPU {

// High-level GPU NNUE evaluation service managing CUDA device lifecycle,
// WDDM-safe persistent search slices, lock-free multi-stream batched evaluation,
// shared lock-free eval cache, and telemetry.
class GpuEvaluator {
   public:
    GpuEvaluator();
    ~GpuEvaluator();

    GpuEvaluator(const GpuEvaluator&)            = delete;
    GpuEvaluator& operator=(const GpuEvaluator&) = delete;

    bool init(int deviceId, std::string& errorOut);
    void shutdown();

    bool upload_network(const Eval::NNUE::Network& net, std::string& errorOut);

    void begin_search();
    void end_search();

    bool evaluate_single_gpu(const Position&            pos,
                             const Eval::NNUE::Network& net,
                             Value&                     outRawNnue);

    bool evaluate_batch_full(const GpuFullRequest* requests, int count, Value* outRawNnue);
    bool evaluate_batch_mlp(const GpuMlpRequest* requests, int count, Value* outRawNnue);

    bool evaluate_delta_batch(
      const std::array<std::array<i16, Eval::NNUE::L1>, COLOR_NB>& parentPermutedAcc,
      const GpuDeltaChild*                                         children,
      int                                                          count,
      Value*                                                       outRawNnue);

    bool evaluate_batch_compact(const GpuCompactPosition* positions,
                                int                       count,
                                Value*                    outRawNnue,
                                Value*                    outScaled);

    static void pack_compact_position(const Position&            pos,
                                      const Eval::NNUE::Network& net,
                                      GpuCompactPosition&        out);

    static bool extract_full_request(const Position&            pos,
                                     const Eval::NNUE::Network& net,
                                     GpuFullRequest&            out);

    static bool extract_delta_child(const Position&            childPos,
                                    const Dirties&             dirties,
                                    const Eval::NNUE::Network& net,
                                    GpuDeltaChild&             out);

    bool probe_shared_cache(Key key, Value& outRawNnue) const;
    void store_shared_cache(Key key, Value rawNnue);
    void clear_shared_cache();

    std::string format_gpu_info() const;
    std::string run_gpu_benchmark(const Eval::NNUE::Network& net);
    bool        auto_tune_batch_size(const Eval::NNUE::Network& net,
                                     std::string*               reportOut = nullptr);

    bool    is_available() const;
    bool    is_enabled() const;
    bool    is_hybrid_active() const;
    bool    is_persistent_active() const;
    GpuMode mode() const;
    int     device_id() const;
    int     batch_size() const;
    bool    is_batch_size_auto() const;
    int     device_count() const;

    void set_enabled(bool enabled);
    void set_mode(GpuMode mode);
    bool set_device(int deviceId, std::string& errorOut);
    void set_batch_size(int batchSize);
    void set_batch_size_auto(bool isAuto);

    int  hybrid_min_depth() const;
    int  hybrid_min_children() const;
    bool hybrid_refresh_to_gpu() const;
    void set_hybrid_min_depth(int minDepth);
    void set_hybrid_min_children(int minChildren);
    void set_hybrid_refresh_to_gpu(bool enabled);

    void     record_cpu_eval();
    void     record_gpu_refresh_eval();
    void     record_cache_hit();
    void     record_cache_miss();
    void     reset_telemetry();
    uint64_t cpu_evals() const;
    uint64_t gpu_evals() const;
    uint64_t gpu_refresh_evals() const;
    uint64_t gpu_batches() const;
    uint64_t cache_hits() const;
    uint64_t cache_misses() const;

   private:
    void persistent_driver_loop();
    void stop_persistent_driver();
    bool claim_persistent_slot(int& claimedIdx);
    bool submit_persistent_full(const GpuFullRequest& req, Value& outRawNnue);

    mutable CudaNnueBackend backend_;
    mutable std::mutex      lifecycleMutex_;
    mutable std::mutex      driverMutex_;

    GpuSharedEvalCache      sharedCache_;

    int                  deviceId_ = 0;
    std::atomic<GpuMode> mode_{GpuMode::Hybrid};
    std::atomic<bool>    enabled_{true};
    std::atomic<int>     batchSize_{256};
    std::atomic<bool>    batchSizeAuto_{true};
    std::atomic<int>     hybridMinDepth_{4};
    std::atomic<int>     hybridMinChildren_{12};
    std::atomic<bool>    hybridRefreshToGpu_{true};

    std::thread             driverThread_;
    std::condition_variable driverCv_;
    std::condition_variable doneCv_;
    bool                    driverStop_       = false;
    bool                    searchActive_     = false;
    std::atomic<bool>       persistentActive_{false};

    std::array<std::atomic<bool>, PERSISTENT_SLOT_COUNT> slotClaimed_{};
    std::atomic<uint32_t>                                nextSlotCursor_{0};

    mutable std::atomic<uint64_t> cpuEvals_{0};
    mutable std::atomic<uint64_t> gpuEvals_{0};
    mutable std::atomic<uint64_t> gpuRefreshEvals_{0};
    mutable std::atomic<uint64_t> gpuBatches_{0};
    std::atomic<uint64_t>         cacheHits_{0};
    std::atomic<uint64_t>         cacheMisses_{0};
};

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_EVALUATOR_H_INCLUDED
