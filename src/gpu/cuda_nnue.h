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

#ifndef GPU_CUDA_NNUE_H_INCLUDED
#define GPU_CUDA_NNUE_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "cuda_common.h"

namespace Stockfish::Eval::NNUE {
struct RawNetworkWeights;
}

namespace Stockfish::GPU {

std::vector<GpuDeviceInfo> query_cuda_devices();

class CudaNnueBackend {
   public:
    CudaNnueBackend() = default;
    ~CudaNnueBackend();

    CudaNnueBackend(const CudaNnueBackend&)            = delete;
    CudaNnueBackend& operator=(const CudaNnueBackend&) = delete;

    bool init(int deviceId, std::string& errorOut);
    void shutdown();

    template<typename RawWeightsT>
    bool upload_network(const RawWeightsT& weights, std::string& errorOut) {
        static_assert(std::is_same_v<RawWeightsT, Eval::NNUE::RawNetworkWeights>,
                      "upload_network expects Eval::NNUE::RawNetworkWeights");
        const std::size_t n = weights.storedLayerStacks;
        if (n == 0 || weights.layerStacks.size() < n)
        {
            errorOut = "Invalid storedLayerStacks count in RawNetworkWeights.";
            return false;
        }
        std::vector<const int32_t*> fc0B(n), fc1B(n), fc2B(n);
        std::vector<const int8_t*>  fc0W(n), fc1W(n), fc2W(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& s = weights.layerStacks[i];
            fc0B[i]       = s.fc0Biases.data();
            fc0W[i]       = s.fc0Weights.data();
            fc1B[i]       = s.fc1Biases.data();
            fc1W[i]       = s.fc1Weights.data();
            fc2B[i]       = s.fc2Biases.data();
            fc2W[i]       = s.fc2Weights.data();
        }
        return upload_network_raw(weights.ftBiases.data(), weights.ftBiases.size(),
                                  weights.psqWeights.data(), weights.psqWeights.size(),
                                  weights.threatAndPpWeights.data(),
                                  weights.threatAndPpWeights.size(),
                                  static_cast<uint32_t>(n), fc0B.data(), fc0W.data(),
                                  fc1B.data(), fc1W.data(), fc2B.data(), fc2W.data(), errorOut);
    }

    bool eval_batch_mlp(const GpuMlpRequest* requests,
                        int                  count,
                        int32_t*             outValues,
                        std::string&         errorOut);

    bool eval_batch_mlp_wmma(const GpuMlpRequest* requests,
                             int                  count,
                             int32_t*             outValues,
                             std::string&         errorOut);

    bool eval_batch_full(const GpuFullRequest* requests,
                         int                   count,
                         int32_t*              outValues,
                         std::string&          errorOut);

    bool eval_delta_batch(const int16_t*       parentAcc,
                          const GpuDeltaChild* children,
                          int                  count,
                          int32_t*             outValues,
                          std::string&         errorOut);

    bool eval_batch_compact(const GpuCompactPosition* positions,
                            int                       count,
                            int32_t*                  outRawNnue,
                            int32_t*                  outScaled,
                            std::string&              errorOut);

    GpuPersistentSlot* persistent_slots();
    int                persistent_slot_count() const;

    bool launch_persistent_slice(int maxSliceMs, std::string& errorOut);
    void signal_persistent_stop();
    bool wait_persistent_slice(std::string& errorOut);

    const GpuDeviceInfo& device_info() const;
    std::size_t          vram_network_bytes() const;
    bool                 is_ready() const;

   private:
    bool upload_network_raw(const int16_t*        ftBiases,
                            std::size_t           ftBiasesCount,
                            const int8_t*         psqWeights,
                            std::size_t           psqWeightsCount,
                            const int8_t*         threatAndPpWeights,
                            std::size_t           threatAndPpWeightsCount,
                            uint32_t              storedLayerStacks,
                            const int32_t* const* fc0Biases,
                            const int8_t* const*  fc0Weights,
                            const int32_t* const* fc1Biases,
                            const int8_t* const*  fc1Weights,
                            const int32_t* const* fc2Biases,
                            const int8_t* const*  fc2Weights,
                            std::string&          errorOut);

    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace Stockfish::GPU

#endif  // #ifndef GPU_CUDA_NNUE_H_INCLUDED
