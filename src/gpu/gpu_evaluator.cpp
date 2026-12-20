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

#include "gpu_evaluator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <vector>

#include "../bitboard.h"
#include "../evaluate.h"
#include "../movegen.h"
#include "../nnue/features/full_threats.h"
#include "../nnue/features/k32h3.h"
#include "../nnue/features/pp_3wide.h"
#include "../nnue/network.h"
#include "../nnue/nnue_accumulator.h"
#include "../nnue/nnue_feature_transformer.h"
#include "../nnue/nnue_raw_weights.h"
#include "../position.h"
#include "../ucioption.h"

namespace Stockfish::GPU {

namespace NN = Eval::NNUE;

static_assert(sizeof(Value) == sizeof(int32_t), "Value must match int32_t for GPU output buffers");

namespace {

const char* mode_to_string(GpuMode m) {
    switch (m)
    {
        case GpuMode::Cpu: return "cpu";
        case GpuMode::Hybrid: return "hybrid";
        case GpuMode::Persistent: return "persistent";
        case GpuMode::Batch: return "batch";
    }
    return "unknown";
}

int compute_block_before(const Position& childPos, const DirtyPiece& dp, Color persp) {
    int enemyQueens = childPos.count<QUEEN>(~persp);
    int heavyCount  = childPos.count<ROOK>() + childPos.count<QUEEN>();

    auto adjust = [&](Square sq, Piece pc, int delta) {
        if (sq == SQ_NONE)
            return;
        const PieceType pt = type_of(pc);
        if (pt == QUEEN)
        {
            heavyCount += delta;
            if (color_of(pc) == ~persp)
                enemyQueens += delta;
        }
        else if (pt == ROOK)
        {
            heavyCount += delta;
        }
    };

    adjust(dp.add_sq, dp.add_pc, -1);
    adjust(dp.remove_sq, dp.remove_pc, +1);
    return enemyQueens > 0 ? 2 : (heavyCount > 0 ? 1 : 0);
}

void unpermute_accumulator_row(const i16* src, i16* dst) {
    const auto invPackus = NN::invert_order(NN::FeatureTransformer::PackusEpi16Order);
    std::copy_n(src, L1, dst);
    NN::permute_buffer<16>(dst, L1, invPackus);
}

void build_mlp_from_permuted_acc(const std::array<std::array<i16, L1>, COLOR_NB>& permutedAcc,
                                 Color                                            stm,
                                 int                                              bucket,
                                 GpuMlpRequest&                                   out) {
    out.bucket            = bucket;
    const Color persp[2]  = {stm, ~stm};
    i16         logical[L1];

    for (int p = 0; p < 2; ++p)
    {
        unpermute_accumulator_row(permutedAcc[persp[p]].data(), logical);
        for (int j = 0; j < L1 / 2; ++j)
        {
            const int32_t s0 = std::clamp<int32_t>(logical[j], 0, NN::FtMaxVal);
            const int32_t s1 = std::clamp<int32_t>(logical[j + L1 / 2], 0, NN::FtMaxVal);
            out.transformed[p * (L1 / 2) + j] = static_cast<uint8_t>((unsigned(s0 * s1)) >> 9);
        }
    }
}

}  // namespace

GpuEvaluator::GpuEvaluator() {
    for (auto& c : slotClaimed_)
        c.store(false, std::memory_order_relaxed);
}

GpuEvaluator::~GpuEvaluator() { shutdown(); }

bool GpuEvaluator::init(int deviceId, std::string& errorOut) {
    std::lock_guard<std::mutex> lock(lifecycleMutex_);
    stop_persistent_driver();
    backend_.shutdown();

    deviceId_ = deviceId;
    if (!backend_.init(deviceId, errorOut))
        return false;

    driverStop_   = false;
    searchActive_ = false;
    driverThread_ = std::thread(&GpuEvaluator::persistent_driver_loop, this);
    return true;
}

void GpuEvaluator::shutdown() {
    std::lock_guard<std::mutex> lock(lifecycleMutex_);
    stop_persistent_driver();
    backend_.shutdown();
}

void GpuEvaluator::stop_persistent_driver() {
    if (driverThread_.joinable())
    {
        {
            std::lock_guard<std::mutex> lk(driverMutex_);
            searchActive_ = false;
            driverStop_   = true;
        }
        backend_.signal_persistent_stop();
        driverCv_.notify_all();
        driverThread_.join();
    }
    persistentActive_.store(false, std::memory_order_release);
}

bool GpuEvaluator::upload_network(const Eval::NNUE::Network& net, std::string& errorOut) {
    std::lock_guard<std::mutex> lock(lifecycleMutex_);
    const bool                  wasSearching = searchActive_;
    if (wasSearching)
        end_search();

    auto raw = std::make_unique<NN::RawNetworkWeights>();
    if (!net.export_raw_weights(*raw))
    {
        errorOut = "Network is not initialized; cannot export raw NNUE weights.";
        return false;
    }

    bool ok = false;
    {
        std::lock_guard<std::mutex> driverLock(driverMutex_);
        sharedCache_.clear();
        ok = backend_.upload_network(*raw, errorOut);
    }
    if (ok && batchSizeAuto_.load(std::memory_order_acquire))
        (void)auto_tune_batch_size(net, nullptr);
    return ok;
}

void GpuEvaluator::begin_search() {
    if (!is_available() || !enabled_.load(std::memory_order_acquire)
        || mode_.load(std::memory_order_acquire) != GpuMode::Persistent)
        return;

    std::unique_lock<std::mutex> lk(driverMutex_);
    if (!driverThread_.joinable() || searchActive_)
        return;

    for (auto& c : slotClaimed_)
        c.store(false, std::memory_order_relaxed);

    GpuPersistentSlot* slots = backend_.persistent_slots();
    const int          cnt   = backend_.persistent_slot_count();
    for (int i = 0; i < cnt; ++i)
        slots[i].state = SLOT_EMPTY;

    searchActive_ = true;
    driverCv_.notify_all();
    doneCv_.wait(lk, [this] { return persistentActive_.load(std::memory_order_acquire) || !searchActive_; });
}

void GpuEvaluator::end_search() {
    std::unique_lock<std::mutex> lk(driverMutex_);
    if (!searchActive_ && !persistentActive_.load(std::memory_order_acquire))
        return;

    searchActive_ = false;
    backend_.signal_persistent_stop();
    driverCv_.notify_all();
    doneCv_.wait(lk, [this] { return !persistentActive_.load(std::memory_order_acquire); });
}

void GpuEvaluator::persistent_driver_loop() {
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lk(driverMutex_);
            driverCv_.wait(lk, [this] { return driverStop_ || searchActive_; });
            if (driverStop_)
                break;
        }

        while (true)
        {
            {
                std::lock_guard<std::mutex> lk(driverMutex_);
                if (driverStop_ || !searchActive_)
                    break;
            }

            std::string err;
            if (!backend_.launch_persistent_slice(120, err))
            {
                std::lock_guard<std::mutex> lk(driverMutex_);
                searchActive_ = false;
                persistentActive_.store(false, std::memory_order_release);
                doneCv_.notify_all();
                break;
            }

            persistentActive_.store(true, std::memory_order_release);
            doneCv_.notify_all();

            backend_.wait_persistent_slice(err);
        }

        {
            std::lock_guard<std::mutex> lk(driverMutex_);
            persistentActive_.store(false, std::memory_order_release);
            doneCv_.notify_all();
        }
    }
}

bool GpuEvaluator::claim_persistent_slot(int& claimedIdx) {
    GpuPersistentSlot* slots     = backend_.persistent_slots();
    const int          slotCount = backend_.persistent_slot_count();
    if (slots == nullptr || slotCount <= 0)
        return false;

    const uint32_t start = nextSlotCursor_.fetch_add(1, std::memory_order_relaxed);
    for (int attempt = 0; attempt < slotCount * 4; ++attempt)
    {
        if (!persistentActive_.load(std::memory_order_acquire))
            return false;

        const int s = static_cast<int>((start + attempt) % slotCount);
        if (!slotClaimed_[s].exchange(true, std::memory_order_acquire))
        {
            if (slots[s].state == SLOT_EMPTY)
            {
                claimedIdx = s;
                return true;
            }
            slotClaimed_[s].store(false, std::memory_order_release);
        }
        if ((attempt + 1) % slotCount == 0)
            std::this_thread::yield();
    }
    return false;
}

bool GpuEvaluator::submit_persistent_full(const GpuFullRequest& req, Value& outRawNnue) {
    int claimedIdx = -1;
    if (!claim_persistent_slot(claimedIdx))
        return false;

    GpuPersistentSlot& slot = backend_.persistent_slots()[claimedIdx];
    slot.kind               = SLOT_KIND_FULL;
    slot.full               = req;
    std::atomic_thread_fence(std::memory_order_release);
    slot.state = SLOT_READY;

    while (slot.state != SLOT_DONE)
    {
        if (!persistentActive_.load(std::memory_order_acquire))
        {
            while (slot.state == SLOT_BUSY)
                std::this_thread::yield();
            if (slot.state == SLOT_DONE)
                break;
            slot.state = SLOT_EMPTY;
            slotClaimed_[claimedIdx].store(false, std::memory_order_release);
            return false;
        }
        std::this_thread::yield();
    }

    std::atomic_thread_fence(std::memory_order_acquire);
    outRawNnue = static_cast<Value>(slot.result);
    slot.state = SLOT_EMPTY;
    std::atomic_thread_fence(std::memory_order_release);
    slotClaimed_[claimedIdx].store(false, std::memory_order_release);

    gpuEvals_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool GpuEvaluator::evaluate_single_gpu(const Position&            pos,
                                       const Eval::NNUE::Network& net,
                                       Value&                     outRawNnue) {
    if (!is_available())
        return false;

    GpuFullRequest req{};
    if (!extract_full_request(pos, net, req))
        return false;

    if (persistentActive_.load(std::memory_order_acquire) && submit_persistent_full(req, outRawNnue))
        return true;

    return evaluate_batch_full(&req, 1, &outRawNnue);
}

bool GpuEvaluator::evaluate_batch_full(const GpuFullRequest* requests,
                                       int                   count,
                                       Value*                outRawNnue) {
    if (!is_available() || count <= 0)
        return count <= 0;

    std::string err;
    if (!backend_.eval_batch_full(requests, count, reinterpret_cast<int32_t*>(outRawNnue), err))
        return false;

    gpuEvals_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    gpuBatches_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool GpuEvaluator::evaluate_batch_mlp(const GpuMlpRequest* requests,
                                      int                  count,
                                      Value*               outRawNnue) {
    if (!is_available() || count <= 0)
        return count <= 0;

    std::string err;
    if (!backend_.eval_batch_mlp(requests, count, reinterpret_cast<int32_t*>(outRawNnue), err))
        return false;

    gpuEvals_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    gpuBatches_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool GpuEvaluator::evaluate_delta_batch(
  const std::array<std::array<i16, Eval::NNUE::L1>, COLOR_NB>& parentPermutedAcc,
  const GpuDeltaChild*                                         children,
  int                                                          count,
  Value*                                                       outRawNnue) {
    if (!is_available() || count <= 0)
        return count <= 0;

    i16 parentLogical[COLOR_NB][L1];
    for (int c = 0; c < COLOR_NB; ++c)
        unpermute_accumulator_row(parentPermutedAcc[c].data(), parentLogical[c]);

    std::string err;
    if (!backend_.eval_delta_batch(&parentLogical[0][0], children, count,
                                   reinterpret_cast<int32_t*>(outRawNnue), err))
        return false;

    gpuEvals_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    gpuBatches_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool GpuEvaluator::evaluate_batch_compact(const GpuCompactPosition* positions,
                                          int                       count,
                                          Value*                    outRawNnue,
                                          Value*                    outScaled) {
    if (!is_available() || count <= 0)
        return count <= 0;

    std::string err;
    if (!backend_.eval_batch_compact(positions, count, reinterpret_cast<int32_t*>(outRawNnue),
                                     reinterpret_cast<int32_t*>(outScaled), err))
        return false;

    gpuEvals_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
    gpuBatches_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void GpuEvaluator::pack_compact_position(const Position&            pos,
                                         const Eval::NNUE::Network& net,
                                         GpuCompactPosition&        out) {
    static_assert(sizeof(Piece) == 1, "Piece must be 1 byte for GpuCompactPosition");
    static_assert(VALUE_TB_LOSS_IN_MAX_PLY + 1 == -31506 && VALUE_TB_WIN_IN_MAX_PLY - 1 == 31506,
                  "CUDA compact scaling bounds must match types.h");

    std::memcpy(out.board, pos.piece_array().data(), 64);
    out.ksq[0]     = static_cast<uint8_t>(pos.square<KING>(WHITE));
    out.ksq[1]     = static_cast<uint8_t>(pos.square<KING>(BLACK));
    out.stm        = static_cast<uint8_t>(pos.side_to_move());
    out.rule50     = static_cast<uint8_t>(std::clamp(pos.rule50_count(), 0, 255));
    out.bucket     = static_cast<int16_t>(net.layer_stack_bucket(pos));
    const int mat  = 521 * pos.count<PAWN>() + pos.non_pawn_material();
    out.material   = static_cast<int16_t>(std::clamp(mat, -32768, 32767));
    out.reserved   = 0;
}

bool GpuEvaluator::extract_full_request(const Position&            pos,
                                        const Eval::NNUE::Network& net,
                                        GpuFullRequest&            out) {
    out.bucket           = net.layer_stack_bucket(pos);
    const Color persp[2] = {pos.side_to_move(), ~pos.side_to_move()};

    for (int p = 0; p < 2; ++p)
    {
        const Color  c        = persp[p];
        const int    psqBlock = NN::PSQFeatureSet::block(pos, c);
        const Square ksq      = pos.square<KING>(c);

        uint8_t  psqCnt = 0;
        Bitboard bb     = pos.pieces();
        while (bb)
        {
            if (psqCnt >= MAX_PSQ_ACTIVE)
                return false;
            const Square sq = pop_lsb(bb);
            const Piece  pc = pos.piece_on(sq);
            out.psqFeatures[p][psqCnt++] =
              NN::PSQFeatureSet::block_offset(psqBlock)
              + NN::PSQFeatureSet::make_index(c, sq, pc, ksq);
        }
        out.psqCount[p] = psqCnt;

        NN::ThreatFeatureSet::IndexList activeThr;
        NN::ThreatFeatureSet::append_active_indices(c, pos, activeThr);
        NN::PairFeatureSet::append_active_indices(c, pos, activeThr);
        if (activeThr.size() > MAX_THREAT_PP_ACTIVE)
            return false;

        out.threatCount[p] = static_cast<uint16_t>(activeThr.size());
        for (std::size_t i = 0; i < activeThr.size(); ++i)
            out.threatFeatures[p][i] = activeThr[i];
    }
    return true;
}

bool GpuEvaluator::extract_delta_child(const Position&            childPos,
                                       const Dirties&             dirties,
                                       const Eval::NNUE::Network& net,
                                       GpuDeltaChild&             out) {
    const auto blockAfter = NN::PSQFeatureSet::block_state(childPos);
    const int  beforeW    = compute_block_before(childPos, dirties.dirtyPiece, WHITE);
    const int  beforeB    = compute_block_before(childPos, dirties.dirtyPiece, BLACK);

    if (NN::PSQFeatureSet::requires_refresh(dirties.dirtyPiece, WHITE, beforeW, blockAfter[WHITE])
        || NN::PSQFeatureSet::requires_refresh(dirties.dirtyPiece, BLACK, beforeB,
                                               blockAfter[BLACK]))
        return false;

    out.stm    = static_cast<uint8_t>(childPos.side_to_move());
    out.bucket = net.layer_stack_bucket(childPos);

    for (int c = 0; c < COLOR_NB; ++c)
    {
        const Color  persp    = static_cast<Color>(c);
        const Square ksq      = childPos.square<KING>(persp);
        const int    psqBlock = blockAfter[c];

        NN::PSQFeatureSet::IndexList    psqRem, psqAdd;
        NN::ThreatFeatureSet::IndexList thrRem, thrAdd;

        NN::PSQFeatureSet::append_changed_indices(persp, ksq, dirties.dirtyPiece, psqRem, psqAdd);
        NN::ThreatFeatureSet::append_changed_indices(persp, ksq, dirties.dirtyThreats, thrRem,
                                                     thrAdd);
        NN::PairFeatureSet::append_changed_indices(persp, ksq, dirties.dirtyPawnPairs, thrRem,
                                                   thrAdd);

        if (psqRem.size() > MAX_DELTA_PSQ || psqAdd.size() > MAX_DELTA_PSQ
            || thrRem.size() > MAX_DELTA_THREAT || thrAdd.size() > MAX_DELTA_THREAT)
            return false;

        out.psqRemCount[c]    = static_cast<uint8_t>(psqRem.size());
        out.psqAddCount[c]    = static_cast<uint8_t>(psqAdd.size());
        out.threatRemCount[c] = static_cast<uint16_t>(thrRem.size());
        out.threatAddCount[c] = static_cast<uint16_t>(thrAdd.size());

        for (std::size_t k = 0; k < psqRem.size(); ++k)
            out.psqRem[c][k] = NN::PSQFeatureSet::block_offset(psqBlock) + psqRem[k];
        for (std::size_t k = 0; k < psqAdd.size(); ++k)
            out.psqAdd[c][k] = NN::PSQFeatureSet::block_offset(psqBlock) + psqAdd[k];
        for (std::size_t k = 0; k < thrRem.size(); ++k)
            out.threatRem[c][k] = thrRem[k];
        for (std::size_t k = 0; k < thrAdd.size(); ++k)
            out.threatAdd[c][k] = thrAdd[k];
    }

    return true;
}

bool GpuEvaluator::probe_shared_cache(Key key, Value& outRawNnue) const {
    return sharedCache_.probe(key, outRawNnue);
}

void GpuEvaluator::store_shared_cache(Key key, Value rawNnue) {
    sharedCache_.store(key, rawNnue);
}

void GpuEvaluator::clear_shared_cache() { sharedCache_.clear(); }

std::string GpuEvaluator::format_gpu_info() const {
    const auto         devices = query_cuda_devices();
    std::ostringstream ss;
    ss << "CUDA devices detected: " << devices.size() << "\n";
    for (const auto& d : devices)
    {
        ss << "  [" << d.deviceId << "] " << d.name << " (sm_" << d.computeMajor
           << d.computeMinor << ", SMs=" << d.smCount << ", WMMA="
           << (d.supportsWmma ? "yes" : "no") << ", VRAM="
           << (d.totalGlobalMem / (1024 * 1024)) << " MiB total, "
           << (d.freeGlobalMem / (1024 * 1024)) << " MiB free)\n";
    }
    const bool ready = backend_.is_ready();
    ss << "Active GPU ready: " << (ready ? "yes" : "no (CPU fallback active)")
       << ", enabled: " << (enabled_.load(std::memory_order_relaxed) ? "true" : "false")
       << ", mode: " << mode_to_string(mode_.load(std::memory_order_relaxed))
       << ", batchSize: " << batchSize_.load(std::memory_order_relaxed)
       << (batchSizeAuto_.load(std::memory_order_relaxed) ? " (auto)" : " (manual)")
       << ", persistentActive: " << (persistentActive_.load(std::memory_order_relaxed) ? "yes" : "no")
       << "\n";
    ss << "Network VRAM bytes: " << backend_.vram_network_bytes() << " ("
       << (backend_.vram_network_bytes() / (1024 * 1024)) << " MiB)\n";
    const uint64_t hits   = cacheHits_.load(std::memory_order_relaxed);
    const uint64_t misses = cacheMisses_.load(std::memory_order_relaxed);
    const uint64_t total  = hits + misses;
    const double   rate   = total > 0 ? (100.0 * static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
    ss << std::fixed << std::setprecision(1);
    ss << "Telemetry: cpuEvals=" << cpuEvals_.load(std::memory_order_relaxed)
       << ", gpuEvals=" << gpuEvals_.load(std::memory_order_relaxed)
       << ", gpuRefreshEvals=" << gpuRefreshEvals_.load(std::memory_order_relaxed)
       << ", gpuBatches=" << gpuBatches_.load(std::memory_order_relaxed)
       << ", cacheHits=" << hits
       << ", cacheMisses=" << misses
       << ", cacheHitRate=" << rate << "%";
    return ss.str();
}

std::string GpuEvaluator::run_gpu_benchmark(const Eval::NNUE::Network& net) {
    if (!backend_.is_ready())
        return "[ERROR] GPU backend is not initialized or NNUE weights are not uploaded.";

    const std::vector<std::string> fens = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
      "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
      "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
      "r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
      "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
      "3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8 w - - 0 1",
      "8/6pk/1p6/8/PP3p1p/5P2/4KP1q/3Q4 w - - 0 1",
      "k7/2n1n3/1nbNbn2/2NbRBn1/1nbRQR2/2NBRBN1/3N1N2/7K w - - 0 1",
      "K7/8/8/BNQNQNB1/N5N1/R1Q1q2r/n5n1/bnqnqnbk w - - 0 1",
      "2r2rk1/1bqnbpp1/1p1ppn1p/pP6/N1p1P3/P2B1N1P/1BP2PP1/R2QR1K1 b - - 0 15",
      "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
      "2k5/3P4/8/8/8/8/4p3/4K3 w - - 0 1",
      "4k3/8/8/3b4/4N3/8/8/2K5 w - - 45 60",
      "1k6/8/8/8/8/8/2R5/6K1 b - - 80 70",
      "2kr3r/ppp2ppp/2n1b3/3q4/3P4/2N2N2/PPP2PPP/R2Q1RK1 b - - 12 12",
      "8/8/3k4/3b4/8/3N4/3K4/8 w - - 90 100",
    };

    auto accStack = std::make_unique<NN::AccumulatorStack>();
    auto caches   = std::make_unique<NN::AccumulatorCaches>(net);

    const int                       nFens = static_cast<int>(fens.size());
    std::vector<Value>              cpuRawRefs(nFens);
    std::vector<Value>              cpuScaledRefs(nFens);
    std::vector<GpuMlpRequest>      mlpReqs(nFens);
    std::vector<GpuFullRequest>     fullReqs(nFens);
    std::vector<GpuCompactPosition> compactReqs(nFens);

    for (int i = 0; i < nFens; ++i)
    {
        Position pos;
        accStack->reset();
        pos.set(fens[i], false);
        cpuRawRefs[i]    = net.evaluate(pos, *accStack, *caches);
        cpuScaledRefs[i] = Eval::scale_evaluation(cpuRawRefs[i], pos);
        build_mlp_from_permuted_acc(accStack->latest().accumulation, pos.side_to_move(),
                                    net.layer_stack_bucket(pos), mlpReqs[i]);
        extract_full_request(pos, net, fullReqs[i]);
        pack_compact_position(pos, net, compactReqs[i]);
    }

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    {
        std::string          err;
        std::vector<int32_t> mlpOut(nFens), fullOut(nFens);
        std::vector<int32_t> compactRawOut(nFens), compactScaledOut(nFens);
        if (!backend_.eval_batch_mlp(mlpReqs.data(), nFens, mlpOut.data(), err)
            || !backend_.eval_batch_full(fullReqs.data(), nFens, fullOut.data(), err)
            || !backend_.eval_batch_compact(compactReqs.data(), nFens, compactRawOut.data(),
                                            compactScaledOut.data(), err))
            return "[ERROR] GPU benchmark failed: " + err;

        int32_t mlpErr = 0, fullErr = 0, compactRawErr = 0, compactScaledErr = 0;
        for (int i = 0; i < nFens; ++i)
        {
            mlpErr           = std::max(mlpErr, std::abs(mlpOut[i] - int32_t(cpuRawRefs[i])));
            fullErr          = std::max(fullErr, std::abs(fullOut[i] - int32_t(cpuRawRefs[i])));
            compactRawErr    = std::max(compactRawErr, std::abs(compactRawOut[i] - int32_t(cpuRawRefs[i])));
            compactScaledErr = std::max(compactScaledErr, std::abs(compactScaledOut[i] - int32_t(cpuScaledRefs[i])));
        }
        const int32_t compactErr = std::max(compactRawErr, compactScaledErr);

        // Delta accuracy check on legal non-refresh children of kiwipete
        Position parentPos;
        accStack->reset();
        parentPos.set(fens[1], false);
        net.evaluate(parentPos, *accStack, *caches);
        const auto parentAcc = accStack->latest().accumulation;
        i16        parentLogical[COLOR_NB][L1];
        for (int c = 0; c < COLOR_NB; ++c)
            unpermute_accumulator_row(parentAcc[c].data(), parentLogical[c]);

        std::vector<GpuDeltaChild> children;
        std::vector<Value>         childRefs;
        for (const auto& m : MoveList<ALL>(parentPos))
        {
            if (!parentPos.legal(m))
                continue;
            Dirties& dirties = accStack->push(parentPos);
            parentPos.do_move(m, parentPos.gives_check(m), dirties);
            GpuDeltaChild child{};
            if (extract_delta_child(parentPos, dirties, net, child))
            {
                children.push_back(child);
                childRefs.push_back(net.evaluate(parentPos, *accStack, *caches));
            }
            accStack->pop();
            parentPos.undo_move(m);
        }

        int32_t              deltaErr = 0;
        std::vector<int32_t> deltaOut(children.size());
        if (!children.empty())
        {
            if (!backend_.eval_delta_batch(&parentLogical[0][0], children.data(),
                                           static_cast<int>(children.size()), deltaOut.data(), err))
                return "[ERROR] GPU delta benchmark failed: " + err;
            for (std::size_t i = 0; i < children.size(); ++i)
                deltaErr = std::max(deltaErr, std::abs(deltaOut[i] - int32_t(childRefs[i])));
        }

        // WMMA INT8 Tensor Core accuracy check (tile 16 copies of each FEN -> 288 >= 256)
        int32_t wmmaErr = 0;
        {
            const int                  wmmaN = nFens * 16;
            std::vector<GpuMlpRequest> wReqs(static_cast<std::size_t>(wmmaN));
            std::vector<int32_t>       wOut(static_cast<std::size_t>(wmmaN));
            for (int i = 0; i < nFens; ++i)
                for (int r = 0; r < 16; ++r)
                    wReqs[i * 16 + r] = mlpReqs[i];
            if (!backend_.eval_batch_mlp_wmma(wReqs.data(), wmmaN, wOut.data(), err))
                return "[ERROR] GPU WMMA benchmark failed: " + err;
            for (int i = 0; i < nFens; ++i)
                for (int r = 0; r < 16; ++r)
                    wmmaErr = std::max(wmmaErr, std::abs(wOut[i * 16 + r] - int32_t(cpuRawRefs[i])));
        }

        ss << "Accuracy (" << nFens << " FENs, " << children.size()
           << " delta children): mlp_max_err=" << mlpErr << ", wmma_max_err=" << wmmaErr
           << ", full_max_err=" << fullErr
           << ", delta_max_err=" << deltaErr << ", compact_max_err=" << compactErr
           << " (raw=" << compactRawErr << ", scaled=" << compactScaledErr << ")\n";

        for (int batchN : {64, 256, 1024, 4096})
        {
            std::vector<GpuMlpRequest>      bMlp(batchN);
            std::vector<GpuFullRequest>     bFull(batchN);
            std::vector<GpuCompactPosition> bCompact(batchN);
            std::vector<int32_t>            bOut(batchN);
            for (int i = 0; i < batchN; ++i)
            {
                bMlp[i]     = mlpReqs[i % nFens];
                bFull[i]    = fullReqs[i % nFens];
                bCompact[i] = compactReqs[i % nFens];
            }

            backend_.eval_batch_mlp(bMlp.data(), batchN, bOut.data(), err);
            backend_.eval_batch_full(bFull.data(), batchN, bOut.data(), err);
            backend_.eval_batch_compact(bCompact.data(), batchN, nullptr, bOut.data(), err);

            constexpr int Iters = 20;
            const auto    t0    = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_batch_mlp(bMlp.data(), batchN, bOut.data(), err);
            const auto t1 = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_batch_full(bFull.data(), batchN, bOut.data(), err);
            const auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_batch_compact(bCompact.data(), batchN, nullptr, bOut.data(), err);
            const auto t3 = std::chrono::steady_clock::now();

            const double usMlp     = std::chrono::duration<double, std::micro>(t1 - t0).count() / Iters;
            const double usFull    = std::chrono::duration<double, std::micro>(t2 - t1).count() / Iters;
            const double usCompact = std::chrono::duration<double, std::micro>(t3 - t2).count() / Iters;
            ss << "Batch " << std::setw(4) << batchN << ": MLP " << (batchN / usMlp) << " MEval/s ("
               << usMlp << " us) | FULL " << (batchN / usFull) << " MEval/s (" << usFull
               << " us) | Compact-" << batchN << " " << (batchN / usCompact) << " MEval/s ("
               << usCompact << " us)\n";
        }

        {
            constexpr int                   CompactN = 8192;
            std::vector<GpuCompactPosition> bCompact(CompactN);
            std::vector<int32_t>            bOut(CompactN);
            for (int i = 0; i < CompactN; ++i)
                bCompact[i] = compactReqs[i % nFens];
            backend_.eval_batch_compact(bCompact.data(), CompactN, nullptr, bOut.data(), err);

            constexpr int Iters = 20;
            const auto    t0    = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_batch_compact(bCompact.data(), CompactN, nullptr, bOut.data(), err);
            const auto   t1        = std::chrono::steady_clock::now();
            const double usCompact = std::chrono::duration<double, std::micro>(t1 - t0).count() / Iters;
            ss << "Compact-" << CompactN << ": " << (CompactN / usCompact) << " MEval/s ("
               << usCompact << " us)\n";
        }

        {
            constexpr int              WmmaN = 4096;
            std::vector<GpuMlpRequest> bWmma(WmmaN);
            std::vector<int32_t>       bOut(WmmaN);
            for (int i = 0; i < WmmaN; ++i)
                bWmma[i] = mlpReqs[i % nFens];
            backend_.eval_batch_mlp_wmma(bWmma.data(), WmmaN, bOut.data(), err);

            constexpr int Iters = 20;
            const auto    t0    = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_batch_mlp_wmma(bWmma.data(), WmmaN, bOut.data(), err);
            const auto   t1     = std::chrono::steady_clock::now();
            const double usWmma = std::chrono::duration<double, std::micro>(t1 - t0).count() / Iters;
            ss << "WMMA-" << WmmaN << ": " << (WmmaN / usWmma) << " MEval/s (" << usWmma
               << " us)\n";
        }

        if (!children.empty())
        {
            constexpr int              DeltaN = 256;
            std::vector<GpuDeltaChild> bDelta(DeltaN);
            std::vector<int32_t>       bOut(DeltaN);
            for (int i = 0; i < DeltaN; ++i)
                bDelta[i] = children[i % children.size()];
            backend_.eval_delta_batch(&parentLogical[0][0], bDelta.data(), DeltaN, bOut.data(),
                                      err);
            constexpr int Iters = 20;
            const auto    t0    = std::chrono::steady_clock::now();
            for (int it = 0; it < Iters; ++it)
                backend_.eval_delta_batch(&parentLogical[0][0], bDelta.data(), DeltaN, bOut.data(),
                                          err);
            const auto   t1      = std::chrono::steady_clock::now();
            const double usDelta = std::chrono::duration<double, std::micro>(t1 - t0).count() / Iters;
            ss << "Delta " << std::setw(4) << DeltaN << ": " << (DeltaN / usDelta) << " MEval/s ("
               << usDelta << " us)";
        }
        std::string tuneReport;
        if (auto_tune_batch_size(net, &tuneReport))
            ss << "\n" << tuneReport;
    }
    return ss.str();
}

bool GpuEvaluator::auto_tune_batch_size(const Eval::NNUE::Network& net, std::string* reportOut) {
    if (!backend_.is_ready())
        return false;

    const GpuDeviceInfo& info    = backend_.device_info();
    const std::size_t    freeMem = info.freeGlobalMem > 0 ? info.freeGlobalMem : (256ULL * 1024 * 1024);
    const std::size_t    maxMem  = freeMem / 4;

    Position pos;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10", false);
    GpuCompactPosition sample{};
    pack_compact_position(pos, net, sample);

    int                                bestBatch = 256;
    double                             bestRate  = 0.0;
    std::vector<GpuCompactPosition>    batch;
    std::vector<int32_t>               outBuf;
    std::string                        err;

    for (int cand : {64, 256, 512, 1024, 2048, 4096, 8192})
    {
        const std::size_t estBytes =
          std::size_t(cand) * (sizeof(GpuCompactPosition) + sizeof(int32_t) * 2) * 2 * CUDA_STREAM_POOL_SIZE;
        if (estBytes > maxMem)
            continue;

        batch.assign(static_cast<std::size_t>(cand), sample);
        outBuf.resize(static_cast<std::size_t>(cand));
        if (!backend_.eval_batch_compact(batch.data(), cand, nullptr, outBuf.data(), err))
            continue;

        constexpr int Iters = 4;
        const auto    t0    = std::chrono::steady_clock::now();
        bool          ok    = true;
        for (int it = 0; it < Iters; ++it)
        {
            if (!backend_.eval_batch_compact(batch.data(), cand, nullptr, outBuf.data(), err))
            {
                ok = false;
                break;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!ok)
            continue;

        const double us   = std::max(1.0, std::chrono::duration<double, std::micro>(t1 - t0).count() / Iters);
        const double rate = static_cast<double>(cand) / us;
        if (rate > bestRate)
        {
            bestRate  = rate;
            bestBatch = cand;
        }
    }

    batchSize_.store(bestBatch, std::memory_order_release);
    if (reportOut != nullptr)
    {
        std::ostringstream rs;
        rs << std::fixed << std::setprecision(2);
        rs << "Auto-tuned GPUBatchSize: " << bestBatch << " (" << bestRate
           << " MEval/s, SMs=" << info.smCount << ", freeVRAM="
           << (freeMem / (1024 * 1024)) << " MiB)";
        *reportOut = rs.str();
    }
    return bestRate > 0.0;
}

bool GpuEvaluator::is_available() const { return backend_.is_ready(); }
bool GpuEvaluator::is_enabled() const { return enabled_.load(std::memory_order_relaxed); }

bool GpuEvaluator::is_hybrid_active() const {
    const GpuMode m = mode_.load(std::memory_order_relaxed);
    return is_available() && enabled_.load(std::memory_order_relaxed) && m != GpuMode::Cpu;
}

bool GpuEvaluator::is_persistent_active() const {
    return persistentActive_.load(std::memory_order_acquire);
}

GpuMode GpuEvaluator::mode() const { return mode_.load(std::memory_order_relaxed); }
int     GpuEvaluator::device_id() const { return deviceId_; }
int     GpuEvaluator::batch_size() const { return batchSize_.load(std::memory_order_relaxed); }
bool    GpuEvaluator::is_batch_size_auto() const {
    return batchSizeAuto_.load(std::memory_order_relaxed);
}
int     GpuEvaluator::device_count() const { return static_cast<int>(query_cuda_devices().size()); }

void GpuEvaluator::set_enabled(bool enabled) {
    if (!enabled)
        end_search();
    enabled_.store(enabled, std::memory_order_release);
}

void GpuEvaluator::set_mode(GpuMode mode) {
    if (mode != GpuMode::Persistent)
        end_search();
    mode_.store(mode, std::memory_order_release);
}

bool GpuEvaluator::set_device(int deviceId, std::string& errorOut) {
    return init(deviceId, errorOut);
}

void GpuEvaluator::set_batch_size(int batchSize) {
    batchSize_.store(std::clamp(batchSize, 16, 16384), std::memory_order_release);
}

void GpuEvaluator::set_batch_size_auto(bool isAuto) {
    batchSizeAuto_.store(isAuto, std::memory_order_release);
}

int  GpuEvaluator::hybrid_min_depth() const { return hybridMinDepth_.load(std::memory_order_relaxed); }
int  GpuEvaluator::hybrid_min_children() const {
    return hybridMinChildren_.load(std::memory_order_relaxed);
}
bool GpuEvaluator::hybrid_refresh_to_gpu() const {
    return hybridRefreshToGpu_.load(std::memory_order_relaxed);
}

void GpuEvaluator::set_hybrid_min_depth(int minDepth) {
    hybridMinDepth_.store(std::clamp(minDepth, 1, 32), std::memory_order_release);
}

void GpuEvaluator::set_hybrid_min_children(int minChildren) {
    hybridMinChildren_.store(std::clamp(minChildren, 2, 64), std::memory_order_release);
}

void GpuEvaluator::set_hybrid_refresh_to_gpu(bool enabled) {
    hybridRefreshToGpu_.store(enabled, std::memory_order_release);
}

void GpuEvaluator::record_cpu_eval() { cpuEvals_.fetch_add(1, std::memory_order_relaxed); }
void GpuEvaluator::record_gpu_refresh_eval() {
    gpuRefreshEvals_.fetch_add(1, std::memory_order_relaxed);
}
void GpuEvaluator::record_cache_hit() { cacheHits_.fetch_add(1, std::memory_order_relaxed); }
void GpuEvaluator::record_cache_miss() { cacheMisses_.fetch_add(1, std::memory_order_relaxed); }

void GpuEvaluator::reset_telemetry() {
    cpuEvals_.store(0, std::memory_order_relaxed);
    gpuEvals_.store(0, std::memory_order_relaxed);
    gpuRefreshEvals_.store(0, std::memory_order_relaxed);
    gpuBatches_.store(0, std::memory_order_relaxed);
    cacheHits_.store(0, std::memory_order_relaxed);
    cacheMisses_.store(0, std::memory_order_relaxed);
}

uint64_t GpuEvaluator::cpu_evals() const { return cpuEvals_.load(std::memory_order_relaxed); }
uint64_t GpuEvaluator::gpu_evals() const { return gpuEvals_.load(std::memory_order_relaxed); }
uint64_t GpuEvaluator::gpu_refresh_evals() const {
    return gpuRefreshEvals_.load(std::memory_order_relaxed);
}
uint64_t GpuEvaluator::gpu_batches() const { return gpuBatches_.load(std::memory_order_relaxed); }
uint64_t GpuEvaluator::cache_hits() const { return cacheHits_.load(std::memory_order_relaxed); }
uint64_t GpuEvaluator::cache_misses() const { return cacheMisses_.load(std::memory_order_relaxed); }

}  // namespace Stockfish::GPU
