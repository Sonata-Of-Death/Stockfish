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

#include "network.h"

#ifdef USE_CUDA
    #include <algorithm>
    #include <array>
#endif
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef USE_CUDA
    #include <iterator>
#endif
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#define INCBIN_SILENCE_BITCODE_WARNING
#include "../incbin/incbin.h"

#include "../bitboard.h"
#include "../evaluate.h"
#include "../misc.h"
#include "../position.h"
#include "../types.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "nnue_misc.h"
#ifdef USE_CUDA
    #include "nnue_raw_weights.h"
#endif
#include "nnz_helper.h"

// Macro to embed the default efficiently updatable neural network (NNUE) file
// data in the engine binary (using incbin.h, by Dale Weiler).
// This macro invocation will declare the following three variables
//     const unsigned char        gEmbeddedNNUEData[];  // a pointer to the embedded data
//     const unsigned char *const gEmbeddedNNUEEnd;     // a marker to the end
//     const unsigned int         gEmbeddedNNUESize;    // the size of the embedded file
// Note that this does not work in Microsoft Visual Studio.
#if !defined(UNIVERSAL_BINARY) && !defined(_MSC_VER) && !defined(NNUE_EMBEDDING_OFF)
INCBIN(EmbeddedNNUE, EvalFileDefaultName);
#elif defined(UNIVERSAL_BINARY_MACOS_X86_SLICE)
// Determined at runtime, see universal/nnue_embed.cpp
extern const unsigned char* const gEmbeddedNNUEData;
extern const unsigned int         gEmbeddedNNUESize;
#elif defined(UNIVERSAL_BINARY)
extern const unsigned char gEmbeddedNNUEData[];
extern const unsigned int  gEmbeddedNNUESize;
#elif defined(_MSC_VER) && defined(STOCKFISH_MSVC_EMBED_NNUE)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
namespace {
constexpr int StockfishNnueResourceId = 101;
bool get_win_embedded_nnue(const unsigned char*& data, unsigned int& size) {
    data        = nullptr;
    size        = 0;
    HRSRC res   = FindResourceA(nullptr, MAKEINTRESOURCEA(StockfishNnueResourceId), RT_RCDATA);
    if (res == nullptr)
        return false;
    DWORD sz    = SizeofResource(nullptr, res);
    HGLOBAL mem = LoadResource(nullptr, res);
    if (sz == 0 || mem == nullptr)
        return false;
    const void* ptr = LockResource(mem);
    if (ptr == nullptr)
        return false;
    data = static_cast<const unsigned char*>(ptr);
    size = static_cast<unsigned int>(sz);
    return true;
}
}  // namespace
#else
const unsigned char gEmbeddedNNUEData[1] = {0x0};
const unsigned int  gEmbeddedNNUESize    = 1;
#endif


namespace Stockfish::Eval::NNUE {

static_assert(std::is_trivially_copyable_v<Network>, "Network must remain trivially copyable");

namespace fs = std::filesystem;

namespace Detail {

// Read evaluation function parameters
template<typename T>
bool read_parameters(std::istream& stream, T& reference) {

    u32 header;
    header = read_little_endian<u32>(stream);
    if (!stream || header != T::get_hash_value())
        return false;
    return reference.read_parameters(stream);
}

}  // namespace Detail

void Network::export_embedded(const std::optional<fs::path>& filename) {
    const unsigned char* embeddedData = nullptr;
    unsigned int         embeddedSize = 0;
#if defined(_MSC_VER) && defined(STOCKFISH_MSVC_EMBED_NNUE)
    (void) get_win_embedded_nnue(embeddedData, embeddedSize);
#else
    if (has_embedded())
    {
        embeddedData = gEmbeddedNNUEData;
        embeddedSize = gEmbeddedNNUESize;
    }
#endif
    if (embeddedData != nullptr && embeddedSize > 0)
    {
        const auto    actualFilename = filename.value_or(EvalFile::defaultName);
        std::ofstream stream(actualFilename, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(embeddedData), std::streamsize(embeddedSize));
        stream.close();

        sync_cout << (stream ? "Network saved successfully to " + actualFilename.string()
                             : "Failed to export a net")
                  << sync_endl;
        return;
    }

    sync_cout << "No embedded network to export" << sync_endl;
}

void Network::load(const fs::path& rootDirectory, fs::path evalfilePath, EvalFile& evalFile) {
#if defined(DEFAULT_NNUE_DIRECTORY)
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory,
                                  fs::path(stringify(DEFAULT_NNUE_DIRECTORY))};
#else
    std::vector<fs::path> dirs = {fs::path{}, rootDirectory};
#endif

    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath && evalfilePath == evalFile.defaultName)
        load_internal(evalFile);

    for (const auto& directory : dirs)
        if (evalFile.current != evalfilePath)
            load_external(directory, evalfilePath, evalFile);

    if (!initialized)
        evalFile.current.reset();
}

int Network::layer_stack(const Position& pos) const {
    const Color    stm    = pos.side_to_move();
    const unsigned band   = (unsigned(pos.count<ALL_PIECES>()) - 1) / 4;
    const int      queens = 2 * bool(pos.pieces(stm, QUEEN)) + bool(pos.pieces(~stm, QUEEN));

    // Pawn layout: 0 if pawns stand on both board halves, 1 if on one half only, 2 if there are no pawns
    constexpr Bitboard QueenSide = FileABB | FileBBB | FileCBB | FileDBB;
    const Bitboard     pawns     = pos.pieces(PAWN);
    const int          layout    = !(pawns & QueenSide) + !(pawns & ~QueenSide);

    // Drop one officer per side. Any remaining bit means that side has at least two.
    const auto extraOfficers = [&](Color c) {
        const Bitboard officers = pos.pieces(c) & ~pos.pieces(PAWN, KING);
        return officers & (officers - 1);
    };
    const bool many = extraOfficers(WHITE) | extraOfficers(BLACK);

    return layerStackIndex[((band * 4 + queens) * 3 + layout) * 2 + many];
}

int Network::layer_stack_bucket(const Position& pos) const { return layer_stack(pos); }

#ifdef USE_CUDA
bool Network::export_raw_weights(RawNetworkWeights& out) const {
    if (!initialized || storedLayerStacks == 0 || storedLayerStacks > LayerStacks)
        return false;

    out.ftBiases.resize(RawNetworkWeights::FtDimensions);
    out.psqWeights.resize(usize(RawNetworkWeights::PsqDimensions)
                          * RawNetworkWeights::FtDimensions);
    out.threatAndPpWeights.resize(usize(RawNetworkWeights::ThreatAndPpDimensions)
                                  * RawNetworkWeights::FtDimensions);

    featureTransformer.export_raw_weights(out.ftBiases.data(), out.psqWeights.data(),
                                          out.threatAndPpWeights.data());

    std::copy(std::begin(layerStackIndex), std::end(layerStackIndex), out.layerStackIndex.begin());
    out.storedLayerStacks = storedLayerStacks;
    out.layerStacks.resize(storedLayerStacks);

    for (IndexType i = 0; i < storedLayerStacks; ++i)
    {
        auto& s = out.layerStacks[i];
        network[i].export_raw_weights(s.fc0Biases.data(), s.fc0Weights.data(), s.fc1Biases.data(),
                                      s.fc1Weights.data(), s.fc2Biases.data(), s.fc2Weights.data());
    }

    return true;
}
#endif

Value Network::evaluate(const Position&    pos,
                        AccumulatorStack&  accumulatorStack,
                        AccumulatorCaches& cache) const {

    constexpr u64 alignment = CacheLineSize;

    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];

    ASSERT_ALIGNED(transformedFeatures, alignment);

    NNZInfo<L1> nnzInfo;

    const int bucket = layer_stack(pos);

    featureTransformer.transform(pos, accumulatorStack, cache, transformedFeatures, nnzInfo);
    const auto positional = network[bucket].propagate(transformedFeatures, nnzInfo);
    return static_cast<Value>(positional);
}


void Network::verify(const std::function<void(std::string_view)>& f,
                     const EvalFile&                              evalFile,
                     fs::path                                     evalfilePath) const {
    if (evalfilePath.empty())
        evalfilePath = evalFile.defaultName;

    if (evalFile.current != evalfilePath)
    {
        if (f)
        {
            std::string msg1 =
              "Network evaluation parameters compatible with the engine must be available.";
            std::string msg2 =
              "The network file " + evalfilePath.string() + " was not loaded successfully.";
            std::string msg3 = "The UCI option EvalFile might need to specify the full path, "
                               "including the directory name, to the network file.";
            std::string msg4 = "The default net can be downloaded from: "
                               "https://tests.stockfishchess.org/api/nn/"
                             + std::string(evalFile.defaultName);
            std::string msg5 = "The engine will be terminated now.";

            std::string msg = "ERROR: " + msg1 + '\n' + "ERROR: " + msg2 + '\n' + "ERROR: " + msg3
                            + '\n' + "ERROR: " + msg4 + '\n' + "ERROR: " + msg5 + '\n';

            f(msg);
        }

        exit(EXIT_FAILURE);
    }

    if (f)
    {
        usize size = sizeof(featureTransformer) + sizeof(NetworkArchitecture) * storedLayerStacks;
        f("NNUE evaluation using " + evalfilePath.string() + " ("
          + std::to_string(size / (1024 * 1024)) + "MiB, ("
          + std::to_string(featureTransformer.InputDimensions) + ", "
          + std::to_string(network[0].TransformedFeatureDimensions) + ", "
          + std::to_string(network[0].FC_0_OUTPUTS) + ", " + std::to_string(network[0].FC_1_OUTPUTS)
          + ", 1))");
    }
}


NnueEvalTrace Network::trace_evaluate(const Position&    pos,
                                      AccumulatorStack&  accumulatorStack,
                                      AccumulatorCaches& cache) const {

    constexpr u64 alignment = CacheLineSize;

    alignas(alignment) TransformedFeatureType transformedFeatures[FeatureTransformer::BufferSize];

    ASSERT_ALIGNED(transformedFeatures, alignment);

    const int bucket = layer_stack(pos);

    NnueEvalTrace t{};
    t.correctBucket = bucket;
    t.layerStacks   = storedLayerStacks;

    NNZInfo<L1> nnzInfo;
    featureTransformer.transform(pos, accumulatorStack, cache, transformedFeatures, nnzInfo);

    for (IndexType b = 0; b < storedLayerStacks; ++b)
    {
        const auto positional = network[b].propagate(transformedFeatures, nnzInfo);
        t.positional[b]       = static_cast<Value>(positional);
    }

    return t;
}


void Network::load_external(const fs::path& dir, const fs::path& evalfilePath, EvalFile& evalFile) {
    std::ifstream stream(dir / evalfilePath, std::ios::binary);

    if (load(stream))
        evalFile.current = evalfilePath;
}


void Network::load_internal(EvalFile& evalFile) {
    // C++ way to prepare a buffer for a memory stream
    class MemoryBuffer: public std::basic_streambuf<char> {
       public:
        MemoryBuffer(char* p, usize n) { setg(p, p, p + n); }
    };

    const unsigned char* embeddedData = nullptr;
    unsigned int         embeddedSize = 0;
#if defined(_MSC_VER) && defined(STOCKFISH_MSVC_EMBED_NNUE)
    if (!get_win_embedded_nnue(embeddedData, embeddedSize))
        return;
#else
    #ifdef UNIVERSAL_BINARY_MACOS_X86_SLICE
    if (gEmbeddedNNUEData == nullptr)  // failed embedded load
        return;
    #endif
    embeddedData = gEmbeddedNNUEData;
    embeddedSize = gEmbeddedNNUESize;
#endif

    MemoryBuffer buffer(const_cast<char*>(reinterpret_cast<const char*>(embeddedData)),
                        usize(embeddedSize));

    std::istream stream(&buffer);

    if (load(stream))
        evalFile.current = evalFile.defaultName;
}

bool Network::load(std::istream& stream) {
    initialized = read_parameters(stream);
    return initialized;
}


usize Network::get_content_hash() const {
    if (!initialized)
        return 0;

    usize h = 0;
    hash_combine(h, featureTransformer);
    for (const u16 f : layerStackFallback)
        hash_combine(h, f);
    for (usize i = 0; i < storedLayerStacks; ++i)
        hash_combine(h, network[i]);
    return h;
}

usize Network::get_layout_hash() {
    usize h = FeatureTransformer::get_layout_hash();
    hash_combine(h, NetworkArchitecture::get_layout_hash());
    hash_combine(h, sizeof(Network));
    return h;
}

// Read network header. It also holds a text description of the net, which the
// engine does not use, so the description is skipped.
bool Network::read_header(std::istream& stream, u32* hashValue) const {
    u32 version, size;

    version    = read_little_endian<u32>(stream);
    *hashValue = read_little_endian<u32>(stream);
    size       = read_little_endian<u32>(stream);
    if (!stream || version != Version)
        return false;

    // Skip the net description
    stream.ignore(size);
    return stream.good();
}


bool Network::read_parameters(std::istream& stream) {
    u32 hashValue;
    if (!read_header(stream, &hashValue))
        return false;
    if (hashValue != Network::hash)
        return false;
    if (read_little_endian<u32>(stream) != LayerStackTableHash
        || read_little_endian<u32>(stream) != RawLayerStacks)
        return false;
    storedLayerStacks = read_little_endian<u32>(stream);
    if (storedLayerStacks == 0 || storedLayerStacks > LayerStacks)
        return false;
    for (u16& f : layerStackFallback)
        if ((f = read_little_endian<u16>(stream)) >= RawLayerStacks)
            return false;
    IndexType stored = 0;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
        if (layerStackFallback[s] == s)
            layerStackIndex[s] = u16(stored++);
    if (stored != storedLayerStacks)
        return false;
    for (IndexType s = 0; s < RawLayerStacks; ++s)
    {
        const u16 f = layerStackFallback[s];
        if (layerStackFallback[f] != f)
            return false;
        layerStackIndex[s] = layerStackIndex[f];
    }
    if (!Detail::read_parameters(stream, featureTransformer))
        return false;
    for (usize i = 0; i < storedLayerStacks; ++i)
        if (!Detail::read_parameters(stream, network[i]))
            return false;
    return stream && stream.peek() == std::ios::traits_type::eof();
}

}  // namespace Stockfish::Eval::NNUE
