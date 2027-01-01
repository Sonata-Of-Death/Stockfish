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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "attacks.h"
#include "bitboard.h"
#include "gpu/gpu_feature_index.h"
#include "misc.h"
#include "nnue/features/full_threats.h"
#include "nnue/features/pp_3wide.h"
#include "nnue/network.h"
#include "nnue/nnue_architecture.h"
#include "nnue/nnue_common.h"
#include "nnue/nnue_feature_transformer.h"
#include "nnue/nnue_raw_weights.h"
#include "position.h"
#include "types.h"

namespace {

using namespace Stockfish;
namespace NN = Eval::NNUE;
using NN::FeatureTransformer;
using NN::Network;
using NN::NetworkArchitecture;
using NN::PairFeatureSet;
using NN::RawLayerStackWeights;
using NN::RawNetworkWeights;
using NN::ThreatFeatureSet;

constexpr u32   LayerStackTableHash = 0x5A7AB1E5u;
constexpr usize FtDims              = FeatureTransformer::OutputDimensions;
constexpr usize PsqDims             = FeatureTransformer::PsqDimensions;
constexpr usize ThreatDims          = ThreatFeatureSet::Dimensions;
constexpr usize PairDims            = PairFeatureSet::Dimensions;

template<typename T>
void write_le(std::ostream& os, const T* data, usize count) {
    os.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

template<typename T>
void write_le_val(std::ostream& os, T val) {
    write_le(os, &val, 1);
}

i16 synth_bias(usize lane) {
    return static_cast<i16>(int((lane * 37 + 13) % 20001) - 10000);
}

i8 synth_weight(u32 section, usize row, usize lane) {
    u32 h = static_cast<u32>(row) * 2654435761u ^ static_cast<u32>(lane) * 2246822519u
          ^ (section * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    int v = static_cast<int>(h % 255u) - 127;
    return static_cast<i8>(v == 0 ? 1 : v);
}

i32 synth_i32(u32 section, usize idx) {
    return static_cast<i32>((section * 10007u + static_cast<u32>(idx) * 97u) % 50000u) - 25000;
}

std::vector<u8> build_active_mask(usize dims, const std::vector<u16>& featuresOfRows) {
    std::vector<u8> active(dims, 0);
    for (u16 f : featuresOfRows)
        if (f < dims)
            active[f] = 1;
    return active;
}

bool compare_biases(const char* label, const std::vector<i16>& exp, const std::vector<i16>& got) {
    if (exp.size() != got.size())
    {
        std::cerr << "[FAIL] " << label << " ftBiases size mismatch\n";
        return false;
    }
    for (usize i = 0; i < exp.size(); ++i)
        if (exp[i] != got[i])
        {
            std::cerr << "[FAIL] " << label << " ftBiases lane=" << i << " expected=" << exp[i]
                      << " actual=" << got[i] << "\n";
            return false;
        }
    return true;
}

bool compare_feature_rows(const char*            label,
                          const char*            section,
                          usize                  dims,
                          const std::vector<u8>& active,
                          const i8*              exp,
                          const i8*              got) {
    for (usize f = 0; f < dims; ++f)
    {
        const bool isActive = active.empty() || active[f] != 0;
        for (usize j = 0; j < FtDims; ++j)
        {
            const i8 want = isActive ? exp[f * FtDims + j] : i8(0);
            const i8 have = got[f * FtDims + j];
            if (have != want)
            {
                std::cerr << "[FAIL] " << label << " " << section << " feature=" << f
                          << " active=" << int(isActive) << " lane=" << j
                          << " expected=" << int(want) << " actual=" << int(have) << "\n";
                return false;
            }
        }
    }
    return true;
}

bool compare_mlp_stack(const char*                 label,
                       usize                       stackIdx,
                       const RawLayerStackWeights& exp,
                       const RawLayerStackWeights& got) {
    auto cmp_i32 = [&](const char* name, const auto& a, const auto& b) {
        for (usize i = 0; i < a.size(); ++i)
            if (a[i] != b[i])
            {
                std::cerr << "[FAIL] " << label << " stack=" << stackIdx << " " << name << "[" << i
                          << "] expected=" << a[i] << " actual=" << b[i] << "\n";
                return false;
            }
        return true;
    };
    auto cmp_i8 = [&](const char* name, const auto& a, const auto& b) {
        for (usize i = 0; i < a.size(); ++i)
            if (a[i] != b[i])
            {
                std::cerr << "[FAIL] " << label << " stack=" << stackIdx << " " << name << "[" << i
                          << "] expected=" << int(a[i]) << " actual=" << int(b[i]) << "\n";
                return false;
            }
        return true;
    };
    return cmp_i32("fc0Biases", exp.fc0Biases, got.fc0Biases)
        && cmp_i8("fc0Weights", exp.fc0Weights, got.fc0Weights)
        && cmp_i32("fc1Biases", exp.fc1Biases, got.fc1Biases)
        && cmp_i8("fc1Weights", exp.fc1Weights, got.fc1Weights)
        && cmp_i32("fc2Biases", exp.fc2Biases, got.fc2Biases)
        && cmp_i8("fc2Weights", exp.fc2Weights, got.fc2Weights);
}

bool compare_full_network(const char*              label,
                          const RawNetworkWeights& exp,
                          const RawNetworkWeights& got) {
    const auto threatActive = build_active_mask(ThreatDims, ThreatFeatureSet::features_of_rows());
    const auto pairActive   = build_active_mask(PairDims, PairFeatureSet::features_of_rows());

    if (!compare_biases(label, exp.ftBiases, got.ftBiases))
        return false;
    if (!compare_feature_rows(label, "threat", ThreatDims, threatActive,
                              exp.threatAndPpWeights.data(), got.threatAndPpWeights.data()))
        return false;
    if (!compare_feature_rows(label, "pair", PairDims, pairActive,
                              exp.threatAndPpWeights.data() + ThreatDims * FtDims,
                              got.threatAndPpWeights.data() + ThreatDims * FtDims))
        return false;
    if (!compare_feature_rows(label, "psq", PsqDims, {}, exp.psqWeights.data(),
                              got.psqWeights.data()))
        return false;
    if (exp.storedLayerStacks != got.storedLayerStacks)
    {
        std::cerr << "[FAIL] " << label << " storedLayerStacks mismatch\n";
        return false;
    }
    for (usize i = 0; i < exp.storedLayerStacks; ++i)
        if (!compare_mlp_stack(label, i, exp.layerStacks[i], got.layerStacks[i]))
            return false;
    return true;
}

std::unique_ptr<RawNetworkWeights> make_synthetic_weights() {
    auto w = std::make_unique<RawNetworkWeights>();
    w->ftBiases.resize(FtDims);
    w->psqWeights.resize(PsqDims * FtDims);
    w->threatAndPpWeights.resize((ThreatDims + PairDims) * FtDims);
    w->storedLayerStacks = 1;
    w->layerStacks.resize(1);

    for (usize j = 0; j < FtDims; ++j)
        w->ftBiases[j] = synth_bias(j);
    for (usize f = 0; f < ThreatDims; ++f)
        for (usize j = 0; j < FtDims; ++j)
            w->threatAndPpWeights[f * FtDims + j] = synth_weight(1, f, j);
    for (usize f = 0; f < PairDims; ++f)
        for (usize j = 0; j < FtDims; ++j)
            w->threatAndPpWeights[(ThreatDims + f) * FtDims + j] = synth_weight(2, f, j);
    for (usize f = 0; f < PsqDims; ++f)
        for (usize j = 0; j < FtDims; ++j)
            w->psqWeights[f * FtDims + j] = synth_weight(3, f, j);

    auto& s = w->layerStacks[0];
    for (usize i = 0; i < s.fc0Biases.size(); ++i)
        s.fc0Biases[i] = synth_i32(4, i);
    for (usize i = 0; i < s.fc0Weights.size(); ++i)
        s.fc0Weights[i] = synth_weight(4, i / 128, i % 128);
    for (usize i = 0; i < s.fc1Biases.size(); ++i)
        s.fc1Biases[i] = synth_i32(5, i);
    for (usize i = 0; i < s.fc1Weights.size(); ++i)
        s.fc1Weights[i] = synth_weight(5, i / 64, i % 64);
    s.fc2Biases[0] = synth_i32(6, 0);
    for (usize i = 0; i < s.fc2Weights.size(); ++i)
        s.fc2Weights[i] = synth_weight(6, 0, i);
    return w;
}

bool write_raw_nnue(const std::filesystem::path& path, const RawNetworkWeights& w) {
    std::ofstream os(path, std::ios::binary);
    if (!os)
        return false;

    const u32 ftHash   = FeatureTransformer::get_hash_value();
    const u32 archHash = NetworkArchitecture::get_hash_value();
    const u32 netHash  = ftHash ^ archHash ^ LayerStackTableHash;
    const std::string desc = "synthetic weight export test";

    write_le_val(os, NN::Version);
    write_le_val(os, netHash);
    write_le_val(os, static_cast<u32>(desc.size()));
    os.write(desc.data(), static_cast<std::streamsize>(desc.size()));
    write_le_val(os, LayerStackTableHash);
    write_le_val(os, static_cast<u32>(NN::RawLayerStacks));
    write_le_val(os, static_cast<u32>(w.storedLayerStacks));
    const std::array<u16, NN::RawLayerStacks> fallback{};
    write_le(os, fallback.data(), fallback.size());

    write_le_val(os, ftHash);
    write_le(os, w.ftBiases.data(), w.ftBiases.size());
    write_le(os, w.threatAndPpWeights.data(), w.threatAndPpWeights.size());
    write_le(os, w.psqWeights.data(), w.psqWeights.size());

    for (usize i = 0; i < w.storedLayerStacks; ++i)
    {
        const auto& s = w.layerStacks[i];
        write_le_val(os, archHash);
        write_le(os, s.fc0Biases.data(), s.fc0Biases.size());
        write_le(os, s.fc0Weights.data(), s.fc0Weights.size());
        write_le(os, s.fc1Biases.data(), s.fc1Biases.size());
        write_le(os, s.fc1Weights.data(), s.fc1Weights.size());
        write_le(os, s.fc2Biases.data(), s.fc2Biases.size());
        write_le(os, s.fc2Weights.data(), s.fc2Weights.size());
    }
    return bool(os);
}

bool read_raw_nnue(const std::filesystem::path& path, RawNetworkWeights& out) {
    std::ifstream is(path, std::ios::binary);
    if (!is)
        return false;

    const u32 version = NN::read_little_endian<u32>(is);
    (void) NN::read_little_endian<u32>(is);
    const u32 descSize = NN::read_little_endian<u32>(is);
    if (!is || version != NN::Version)
        return false;
    is.ignore(descSize);
    if (NN::read_little_endian<u32>(is) != LayerStackTableHash
        || NN::read_little_endian<u32>(is) != NN::RawLayerStacks)
        return false;
    out.storedLayerStacks = NN::read_little_endian<u32>(is);
    if (!is || out.storedLayerStacks == 0 || out.storedLayerStacks > NN::LayerStacks)
        return false;
    is.ignore(static_cast<std::streamsize>(NN::RawLayerStacks * sizeof(u16)));
    if (NN::read_little_endian<u32>(is) != FeatureTransformer::get_hash_value())
        return false;

    out.ftBiases.resize(FtDims);
    out.threatAndPpWeights.resize((ThreatDims + PairDims) * FtDims);
    out.psqWeights.resize(PsqDims * FtDims);
    NN::read_little_endian(is, out.ftBiases.data(), out.ftBiases.size());
    NN::read_little_endian(is, out.threatAndPpWeights.data(), out.threatAndPpWeights.size());
    NN::read_little_endian(is, out.psqWeights.data(), out.psqWeights.size());

    out.layerStacks.resize(out.storedLayerStacks);
    for (usize i = 0; i < out.storedLayerStacks; ++i)
    {
        auto& s = out.layerStacks[i];
        if (NN::read_little_endian<u32>(is) != NetworkArchitecture::get_hash_value())
            return false;
        NN::read_little_endian(is, s.fc0Biases.data(), s.fc0Biases.size());
        NN::read_little_endian(is, s.fc0Weights.data(), s.fc0Weights.size());
        NN::read_little_endian(is, s.fc1Biases.data(), s.fc1Biases.size());
        NN::read_little_endian(is, s.fc1Weights.data(), s.fc1Weights.size());
        NN::read_little_endian(is, s.fc2Biases.data(), s.fc2Biases.size());
        NN::read_little_endian(is, s.fc2Weights.data(), s.fc2Weights.size());
    }
    return is && is.peek() == std::ios::traits_type::eof();
}

bool load_and_export(const std::filesystem::path& path, RawNetworkWeights& out) {
    auto net = std::make_unique<Network>();
    NN::EvalFile evalFile;
    evalFile.current = std::nullopt;
    net->load_external(path.parent_path(), path.filename(), evalFile);
    if (!evalFile.current.has_value())
        return false;
    return net->export_raw_weights(out);
}

bool check_synthetic_roundtrip() {
    const auto tempPath = std::filesystem::temp_directory_path() / "sf_test_weight_export.nnue";
    auto       expected = make_synthetic_weights();
    auto       exported = std::make_unique<RawNetworkWeights>();

    bool ok = write_raw_nnue(tempPath, *expected) && load_and_export(tempPath, *exported)
           && compare_full_network("synthetic", *expected, *exported);

    std::error_code ec;
    std::filesystem::remove(tempPath, ec);
    if (ok)
        std::cout << "[PASS] synthetic unique-row export matches feature-index order\n";
    return ok;
}

bool check_real_nnue(const std::filesystem::path& path) {
    auto expected = std::make_unique<RawNetworkWeights>();
    auto exported = std::make_unique<RawNetworkWeights>();
    if (!read_raw_nnue(path, *expected))
    {
        std::cerr << "[FAIL] could not read raw .nnue file: " << path.string() << "\n";
        return false;
    }
    if (!load_and_export(path, *exported))
    {
        std::cerr << "[FAIL] could not load/export .nnue via Network: " << path.string() << "\n";
        return false;
    }
    const bool ok = compare_full_network("real_nnue", *expected, *exported);
    if (ok)
        std::cout << "[PASS] real .nnue row-by-row export matches: " << path.string() << "\n";
    return ok;
}

// Not inlined: mirrors upstream full_threats.cpp workaround for MSVC 14.52
// miscompiling lut1 + lut2 inside the nested threat-enumeration loop.
sf_never_inline u32 lut_threat_index(const u32 lut1[PIECE_NB][PIECE_NB][2],
                                     const u16 lut2[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB],
                                     Piece     attacker,
                                     Square    from,
                                     Square    to,
                                     Piece     attacked) {
    return lut1[attacker][attacked][from < to] + lut2[type_of(attacker)][from][to];
}

bool check_threat_indexing() {
    const auto active = build_active_mask(ThreatDims, ThreatFeatureSet::features_of_rows());
    const std::array<Piece, 12> pieces = {
      W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
      B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    };
    u32 lut1[PIECE_NB][PIECE_NB][2]{};
    u16 lut2[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB]{};
    GPU::copy_threat_luts(lut1, lut2);

    std::vector<u8> seen(ThreatDims, 0);
    for (Piece attacker : pieces)
        for (Piece attacked : pieces)
        {
            const PieceType pt = type_of(attacker);
            if (ThreatFeatureSet::map[pt - 1][type_of(attacked) - 1] < 0)
                continue;
            const Square lo = pt == PAWN ? SQ_A2 : SQ_A1;
            const Square hi = pt == PAWN ? SQ_H7 : SQ_H8;
            for (Square from = lo; from <= hi; ++from)
                for (Bitboard b = Attacks::attacks_bb(pt, from, color_of(attacker)); b;)
                {
                    const Square to  = pop_lsb(b);
                    const auto   idx = GPU::make_threat_index(WHITE, attacker, from, to, attacked, SQ_H1);
                    const auto   lut = lut_threat_index(lut1, lut2, attacker, from, to, attacked);
                    if (idx != lut)
                    {
                        std::cerr << "[FAIL] threat LUT mismatch: attacker=" << int(attacker)
                                  << " attacked=" << int(attacked) << " from=" << int(from)
                                  << " to=" << int(to) << " idx=" << idx << " lut=" << lut << "\n";
                        return false;
                    }
                    if (idx < ThreatDims)
                    {
                        if (!active[idx])
                        {
                            std::cerr << "[FAIL] threat idx " << idx << " not in features_of_rows()\n";
                            return false;
                        }
                        seen[idx] = 1;
                    }
                }
        }
    for (usize f = 0; f < ThreatDims; ++f)
        if (active[f] != seen[f])
        {
            std::cerr << "[FAIL] threat active set mismatch at feature=" << f
                      << " expected=" << int(active[f]) << " seen=" << int(seen[f]) << "\n";
            return false;
        }
    std::cout << "[PASS] GPU threat indexing matches FullThreats::features_of_rows()\n";
    return true;
}

bool check_pair_indexing() {
    const auto      active = build_active_mask(PairDims, PairFeatureSet::features_of_rows());
    std::vector<u8> seen(PairDims, 0);

    for (int c1 : {WHITE, BLACK})
        for (int c2 : {WHITE, BLACK})
            for (Square a = SQ_A2; a <= SQ_H7; ++a)
                for (Bitboard b = pawn_pair_bb(a); b;)
                {
                    const Square sq2 = pop_lsb(b);
                    if (a == sq2 && c1 == c2)
                        continue;
                    const auto idx = GPU::make_pair_index(WHITE, Color(c1), a, sq2, Color(c2), SQ_H1);
                    if (idx < PairFeatureSet::IndexBase || idx >= PairFeatureSet::IndexBase + PairDims)
                    {
                        std::cerr << "[FAIL] pair idx out of range: " << idx << "\n";
                        return false;
                    }
                    const usize rel = idx - PairFeatureSet::IndexBase;
                    if (!active[rel])
                    {
                        std::cerr << "[FAIL] pair feature " << rel << " not in features_of_rows()\n";
                        return false;
                    }
                    seen[rel] = 1;
                }
    // features_of_rows() also includes the 48 impossible mixed-color pairs
    // where both pawns occupy the same board square (excluded by pawn_pair_bb).
    usize sameSqMixedCount = 0;
    for (usize f = 0; f < PairDims; ++f)
    {
        if (active[f] == seen[f])
            continue;
        if (active[f] && !seen[f])
        {
            usize hi = 1;
            while (hi * (hi + 1) / 2 <= f)
                ++hi;
            const usize lo = f - hi * (hi - 1) / 2;
            if (lo < 48 && hi == lo + 48)
            {
                ++sameSqMixedCount;
                continue;
            }
        }
        std::cerr << "[FAIL] pair active set mismatch at feature=" << f
                  << " expected=" << int(active[f]) << " seen=" << int(seen[f]) << "\n";
        return false;
    }
    if (sameSqMixedCount != 48)
    {
        std::cerr << "[FAIL] expected 48 unreachable same-square mixed pairs, got "
                  << sameSqMixedCount << "\n";
        return false;
    }
    std::cout << "[PASS] GPU pair indexing matches PP_3Wide::features_of_rows() (+48 unreachable same-sq mixed)\n";
    return true;
}

}  // namespace

int main(int argc, char* argv[]) {
    bool ok = check_synthetic_roundtrip() && check_threat_indexing() && check_pair_indexing();
    if (ok && argc >= 2)
        ok = check_real_nnue(argv[1]);

    if (!ok)
        return 1;
    std::cout << "[PASS] All weight export and feature indexing checks passed.\n";
    return 0;
}
