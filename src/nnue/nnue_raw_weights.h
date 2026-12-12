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

#ifndef NNUE_RAW_WEIGHTS_H_INCLUDED
#define NNUE_RAW_WEIGHTS_H_INCLUDED

#include <array>
#include <vector>

#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_feature_transformer.h"

namespace Stockfish::Eval::NNUE {

// Unpermuted, logical row-major layer stack parameters for GPU upload.
struct RawLayerStackWeights {
    static constexpr IndexType Fc0InputDimensions =
      NetworkArchitecture::TransformedFeatureDimensions;
    static constexpr int       Fc0OutputDimensions = NetworkArchitecture::FC_0_OUTPUTS;
    static constexpr IndexType Fc1InputDimensions  = Fc0OutputDimensions * 2;
    static constexpr int       Fc1OutputDimensions = NetworkArchitecture::FC_1_OUTPUTS;
    static constexpr IndexType Fc2InputDimensions =
      Fc0OutputDimensions * 2 + Fc1OutputDimensions * 2;
    static constexpr int Fc2OutputDimensions = 1;

    static_assert(Fc0InputDimensions == decltype(NetworkArchitecture::fc_0)::PaddedInputDimensions);
    static_assert(Fc1InputDimensions == decltype(NetworkArchitecture::fc_1)::PaddedInputDimensions);
    static_assert(Fc2InputDimensions == decltype(NetworkArchitecture::fc_2)::PaddedInputDimensions);

    std::array<i32, Fc0OutputDimensions>                     fc0Biases{};
    std::array<i8, Fc0OutputDimensions * Fc0InputDimensions> fc0Weights{};
    std::array<i32, Fc1OutputDimensions>                     fc1Biases{};
    std::array<i8, Fc1OutputDimensions * Fc1InputDimensions> fc1Weights{};
    std::array<i32, Fc2OutputDimensions>                     fc2Biases{};
    std::array<i8, Fc2OutputDimensions * Fc2InputDimensions> fc2Weights{};
};

// Complete unpermuted NNUE parameters exported from a loaded Network.
struct RawNetworkWeights {
    static constexpr IndexType FtDimensions          = FeatureTransformer::OutputDimensions;
    static constexpr IndexType PsqDimensions         = FeatureTransformer::PsqDimensions;
    static constexpr IndexType ThreatAndPpDimensions = FeatureTransformer::ThreatAndPpDimensions;
    static constexpr IndexType NumLayerStacks        = RawLayerStacks;

    std::vector<BiasType>             ftBiases;
    std::vector<WeightType>           psqWeights;
    std::vector<ThreatWeightType>     threatAndPpWeights;
    std::array<u16, NumLayerStacks>   layerStackIndex{};
    IndexType                         storedLayerStacks = 0;
    std::vector<RawLayerStackWeights> layerStacks;
};

}  // namespace Stockfish::Eval::NNUE

#endif  // #ifndef NNUE_RAW_WEIGHTS_H_INCLUDED
