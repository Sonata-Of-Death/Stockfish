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

#include "engine.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <ostream>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "evaluate.h"
#include "gpu/gpu_batch_analyzer.h"
#include "misc.h"
#include "nnue/network.h"
#include "nnue/nnue_common.h"
#include "numa.h"
#include "perft.h"
#include "position.h"
#include "search.h"
#include "shm.h"
#include "syzygy/tbprobe.h"
#include "types.h"
#include "uci.h"
#include "ucioption.h"

namespace Stockfish {

namespace GPU {
class GpuEvaluator;
}

namespace NN = Eval::NNUE;

namespace {

std::vector<std::string> split_shell_args(const std::string& line) {
    std::vector<std::string> args;
    std::size_t              i = 0;
    while (i < line.size())
    {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
            ++i;
        if (i >= line.size())
            break;
        std::string tok;
        while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])))
        {
            if (line[i] == '"' || line[i] == '\'')
            {
                const char q = line[i++];
                while (i < line.size() && line[i] != q)
                    tok.push_back(line[i++]);
                if (i < line.size())
                    ++i;
            }
            else
                tok.push_back(line[i++]);
        }
        args.push_back(std::move(tok));
    }
    return args;
}

bool parse_int_arg(const std::string& text, int& out) {
    if (text.empty())
        return false;
    const char* first = text.data();
    const char* last  = first + text.size();
    auto [ptr, ec]    = std::from_chars(first, last, out);
    return ec == std::errc{} && ptr == last;
}

#ifdef USE_CUDA
GPU::GpuMode parse_gpu_mode(const Option& o) {
    if (o == "persistent")
        return GPU::GpuMode::Persistent;
    if (o == "batch")
        return GPU::GpuMode::Batch;
    if (o == "cpu")
        return GPU::GpuMode::Cpu;
    return GPU::GpuMode::Hybrid;
}
#endif

}  // namespace

int MaxThreads = std::max(1024, 4 * int(get_hardware_concurrency()));

// The default configuration will attempt to group L3 domains up to 32 threads.
// This size was found to be a good balance between the Elo gain of increased
// history sharing and the speed loss from more cross-cache accesses (see
// PR#6526). The user can always explicitly override this behavior.
constexpr NumaAutoPolicy DefaultNumaPolicy = BundledL3Policy{32};

Engine::Engine(std::optional<std::filesystem::path> path) :
    binaryDirectory(path ? CommandLine::get_binary_directory(*path) : std::filesystem::path{}),
    numaContext(NumaConfig::from_system(DefaultNumaPolicy)),
#ifdef USE_CUDA
    gpuEvaluator(std::make_unique<GPU::GpuEvaluator>()),
#endif
    threads(),
    networkFile{std::nullopt},
    network(load_default_network()) {

    pos.set(StartFEN, false);

    options.add(  //
      "Debug Log File", Option("", [](const Option& o) {
          start_logger(path_from_utf8(std::string(o)));
          return std::nullopt;
      }));

    options.add(  //
      "NumaPolicy", Option("auto", [this](const Option& o) {
          if (!set_numa_config_from_option(o))
          {
              sync_cout << "info string CRITICAL ERROR: NumaPolicy: invalid value '"
                        << std::string(o) << "'" << sync_endl;
              std::exit(EXIT_FAILURE);
          }
          return numa_config_information_as_string() + "\n"
               + thread_allocation_information_as_string();
      }));

    options.add(  //
      "Threads", Option(1, 1, MaxThreads, [this](const Option& o) {
          if (dirty || threads.num_threads() != usize(o))
              resize_threads();
          return thread_allocation_information_as_string();
      }));

    options.add(  //
      "Hash", Option(16, 1, MaxHashMB, [this](const Option& o) {
          if (dirty || tt.size() != usize(o))
              set_tt_size(o);
          return std::nullopt;
      }));

    options.add(  //
      "Clear Hash", Option([this](const Option&) {
          search_clear();
          return std::nullopt;
      }));

    options.add(  //
      "Ponder", Option(false));

    options.add(  //
      "MultiPV", Option(1, 1, MAX_MOVES));

    options.add("Skill Level", Option(20, 0, 20));

    options.add("Move Overhead", Option(10, 0, 5000));

    options.add("nodestime", Option(0, 0, 10000));

    options.add("UCI_Chess960", Option(false));

    options.add("UCI_LimitStrength", Option(false));

    options.add("UCI_Elo",
                Option(Stockfish::Search::Skill::LowestElo, Stockfish::Search::Skill::LowestElo,
                       Stockfish::Search::Skill::HighestElo));

    options.add("UCI_ShowWDL", Option(false));

    options.add(  //
      "SyzygyPath", Option("", [](const Option& o) {
          Tablebases::init(o);
          return std::nullopt;
      }));

    options.add("SyzygyProbeDepth", Option(1, 1, 100));

    options.add("Syzygy50MoveRule", Option(true));

    options.add("SyzygyProbeLimit", Option(7, 0, 7));

    options.add(  //
      "EvalFile", Option(EvalFileDefaultName, [this](const Option& o) {
          load_network(path_from_utf8(std::string(o)));
          return std::nullopt;
      }));

#ifdef USE_CUDA
    register_gpu_options();
#endif

    resize_threads();
    dirty = false;
}

#ifdef USE_CUDA
// Initializes the CUDA backend on device 0 and uploads the network. On failure
// (no device, unsupported compute capability, driver error) the evaluator is
// switched to CPU mode and the reason is kept for gpuinfo.
bool Engine::init_gpu_backend() {
    gpuInitError.clear();
    if (gpuEvaluator->init(0, gpuInitError) && gpuEvaluator->upload_network(*network, gpuInitError))
        return true;

    gpuEvaluator->set_enabled(false);
    gpuEvaluator->set_mode(GPU::GpuMode::Cpu);
    return false;
}

void Engine::register_gpu_options() {
    const bool        gpuAvailable = init_gpu_backend();
    const int         maxDevice    = std::max(0, gpuEvaluator->device_count() - 1);
    const char* modeCombo = "cpu var hybrid var persistent var batch";

    options.add("UseGPU", Option(gpuAvailable, [this](const Option& o) {
                    gpuEvaluator->set_enabled(int(o) != 0);
                    return std::nullopt;
                }));

    options.add("GPUDevice", Option(0, 0, maxDevice, [this](const Option& o) {
                    std::string err;
                    if (!gpuEvaluator->set_device(int(o), err))
                        return std::optional<std::string>{"GPUDevice error: " + err};
                    if (!gpuEvaluator->upload_network(*network, err))
                        return std::optional<std::string>{"GPU network upload error: " + err};
                    gpuInitError.clear();
                    return std::optional<std::string>{std::nullopt};
                }));

    options.add("GPUMode", Option(modeCombo, "cpu", [this](const Option& o) {
                    gpuEvaluator->set_mode(parse_gpu_mode(o));
                    return std::nullopt;
                }));

    options.add("GPUBatchSize", Option("auto", [this](const Option& o) {
                    const std::string val = std::string(o);
                    std::string       low = val;
                    for (char& c : low)
                        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (low == "auto")
                    {
                        gpuEvaluator->set_batch_size_auto(true);
                        std::string report;
                        if (gpuEvaluator->is_available()
                            && gpuEvaluator->auto_tune_batch_size(*network, &report))
                            return std::optional<std::string>{report};
                        return std::optional<std::string>{std::nullopt};
                    }
                    int parsed = 0;
                    if (!parse_int_arg(val, parsed) || parsed < 16 || parsed > 16384)
                        return std::optional<std::string>{
                          "Invalid GPUBatchSize '" + val + "'; expected 'auto' or 16..16384"};
                    gpuEvaluator->set_batch_size_auto(false);
                    gpuEvaluator->set_batch_size(parsed);
                    return std::optional<std::string>{std::nullopt};
                }));

    options.add("GPUHybridMinDepth", Option(4, 1, 32, [this](const Option& o) {
                    gpuEvaluator->set_hybrid_min_depth(int(o));
                    return std::nullopt;
                }));

    options.add("GPUHybridMinChildren", Option(12, 2, 64, [this](const Option& o) {
                    gpuEvaluator->set_hybrid_min_children(int(o));
                    return std::nullopt;
                }));

    options.add("GPUHybridRefreshToGPU", Option(true, [this](const Option& o) {
                    gpuEvaluator->set_hybrid_refresh_to_gpu(int(o) != 0);
                    return std::nullopt;
                }));
}
#endif

std::variant<u64, PositionSetError>
Engine::perft(const std::string& fen, Depth depth, bool isChess960) {
    verify_network();

    return Benchmark::perft(fen, depth, isChess960);
}

void Engine::go(Search::LimitsType& limits) {
    finish_search();

    dirty = true;
    assert(limits.perft == 0);
    verify_network();

    // 'mate' alone does not end a search, and neither does the opponent's clock
    searchIsBounded =
      !limits.infinite
      && (limits.depth || limits.nodes || limits.movetime || limits.time[pos.side_to_move()]);

#ifdef USE_CUDA
    gpuEvaluator->begin_search();
#endif

    threads.start_thinking(options, pos, limits);
}

void Engine::stop() { threads.stop = true; }

void Engine::search_clear() {
    finish_search();

    // TODO: does not work with multiple instances
    Tablebases::init(options["SyzygyPath"]);  // Free mapped files

    if (!dirty)
        return;

    tt.clear(threads);  // initializes TT
    threads.clear();    // initializes histories
#ifdef USE_CUDA
    gpuEvaluator->clear_shared_cache();
#endif

    dirty = false;
}

void Engine::set_on_update_no_moves(std::function<void(const Engine::InfoShort&)>&& f) {
    updateContext.onUpdateNoMoves = std::move(f);
}

void Engine::set_on_update_full(std::function<void(const Engine::InfoFull&)>&& f) {
    updateContext.onUpdateFull = std::move(f);
}

void Engine::set_on_iter(std::function<void(const Engine::InfoIter&)>&& f) {
    updateContext.onIter = std::move(f);
}

void Engine::set_on_bestmove(std::function<void(std::string_view, std::string_view)>&& f) {
    updateContext.onBestmove = std::move(f);
}

void Engine::set_on_start(std::function<void()>&& f) { updateContext.onStart = std::move(f); }

void Engine::set_on_verify_network(std::function<void(std::string_view)>&& f) {
    onVerifyNetwork = std::move(f);
}

void Engine::wait_for_search_finished() const {
    threads.main_thread()->wait_for_search_finished();
#ifdef USE_CUDA
    gpuEvaluator->end_search();
#endif
}

void Engine::finish_search() {
    if (!searchIsBounded || threads.main_manager()->ponder)
        stop();

    wait_for_search_finished();
}

std::optional<PositionSetError> Engine::set_position(const std::string&              fen,
                                                     const std::vector<std::string>& moves) {
    auto err = pos.set(fen, options["UCI_Chess960"]);
    if (err.has_value())
        return err;

    for (const auto& move : moves)
    {
        auto m = UCIEngine::to_move(pos, move);

        if (m == Move::none())
            return PositionSetError("Illegal move: " + move);

        pos.do_move(m);
    }

    return std::nullopt;
}

// modifiers

bool Engine::set_numa_config_from_option(const std::string& o) {
    if (o == "auto" || o == "system")
        numaContext.set_numa_config(NumaConfig::from_system(DefaultNumaPolicy));
    else if (o == "hardware")
        // Don't respect affinity set in the system.
        numaContext.set_numa_config(NumaConfig::from_system(DefaultNumaPolicy, false));
    else if (o == "none")
        numaContext.set_numa_config(NumaConfig{});
    else
    {
        auto parsed = NumaConfig::from_string(o);
        if (!parsed.has_value())
            return false;
        numaContext.set_numa_config(std::move(*parsed));
    }

    // Force reallocation of threads in case affinities need to change.
    resize_threads();
    threads.ensure_network_replicated();
    return true;
}

void Engine::resize_threads() {
    threads.wait_for_search_finished();
    threads.set(numaContext.get_numa_config(),
                {options, threads, tt, sharedHists, network
#ifdef USE_CUDA
                 ,
                 gpuEvaluator.get()
#endif
                },
                updateContext);

    // Reallocate the hash with the new threadpool size
    set_tt_size(options["Hash"]);
    dirty = false;  // threads.set clears histories, set_tt_size clears tt
    threads.ensure_network_replicated();
}

void Engine::set_tt_size(usize mb) {
    wait_for_search_finished();
    tt.resize(mb, threads);
}

void Engine::set_ponderhit(bool b) { threads.main_manager()->ponder = b; }

// network related

void Engine::verify_network() const {
    const auto file = path_from_utf8(std::string(options["EvalFile"]));
    network->verify(onVerifyNetwork, networkFile, file);

    auto statuses = network.get_status_and_errors();
    for (usize i = 0; i < statuses.size(); ++i)
    {
        const auto [status, error] = statuses[i];
        std::string message        = "Network replica " + std::to_string(i + 1) + ": ";
        if (status == SystemWideSharedConstantAllocationStatus::NoAllocation)
            message += "No allocation.";
        else if (status == SystemWideSharedConstantAllocationStatus::LocalMemory)
            message += "Local memory.";
        else if (status == SystemWideSharedConstantAllocationStatus::SharedMemory)
            message += "Shared memory.";
        else
            message += "Unknown status.";

        if (error.has_value())
            message += " " + *error;

        onVerifyNetwork(message);
    }
}

LazyNumaReplicatedSystemWide<NN::Network> Engine::load_default_network() {
    // The embedded network is determined by the executable, which the shared memory
    // is specific to. So the network is shared under its name and the engine version
    // instead of under a hash of its content. That allows loading it straight into the
    // shared memory, and not loading it at all if another process shares it already.
    if (NN::Network::has_embedded())
    {
        usize id = hash_string(EvalFileDefaultName);

        // Another build at the same path may store the network differently, and its version can
        // have the same name.
        hash_combine(id, hash_string(engine_version_info()));
        hash_combine(id, NN::Network::get_layout_hash());

#if defined(ARCH)
        // A universal binary holds several architectures, which store the network differently.
        hash_combine(id, hash_string(stringify(ARCH)));
#endif

        LazyNumaReplicatedSystemWide<NN::Network> embedded(numaContext, id, [](NN::Network& net) {
            NN::EvalFile file;
            net.load_internal(file);
            return file.current.has_value();
        });

        if (embedded.has_value())
        {
            networkFile.current = networkFile.defaultName;
            return embedded;
        }
    }

    return {numaContext, get_default_network()};
}

LargePagePtr<Eval::NNUE::Network> Engine::get_default_network() {

    auto network_ = make_unique_large_page<NN::Network>();

    network_->load(binaryDirectory, std::filesystem::path{}, networkFile);

    return network_;
}

void Engine::load_network(const std::filesystem::path& file) {
    network.modify_and_replicate(
      [this, &file](NN::Network& network_) { network_.load(binaryDirectory, file, networkFile); });
    threads.clear();
    threads.ensure_network_replicated();
#ifdef USE_CUDA
    gpuEvaluator->clear_shared_cache();
    if (gpuEvaluator->is_available())
    {
        std::string err;
        gpuEvaluator->upload_network(*network, err);
    }
#endif
}

void Engine::save_network(const std::optional<std::filesystem::path>& file) {
    NN::Network::export_embedded(file);
}

// utility functions

void Engine::trace_eval() const {
    std::unique_ptr<Position> p = std::make_unique<Position>();
    p->set(pos.fen(), options["UCI_Chess960"]);

    verify_network();

    sync_cout << "\n" << Eval::trace(*p, *network) << sync_endl;
}

std::string Engine::gpu_info_string() const {
#ifdef USE_CUDA
    const std::string info = gpuEvaluator->format_gpu_info();
    return gpuInitError.empty() ? info : info + "\nGPU init error: " + gpuInitError;
#else
    return "GPU support: disabled (built without CUDA)";
#endif
}

std::string Engine::run_gpu_benchmark() const {
#ifdef USE_CUDA
    if (!gpuEvaluator->is_available())
        return "GPU benchmark skipped: no usable CUDA device (CPU fallback active)";
    verify_network();
    return gpuEvaluator->run_gpu_benchmark(*network);
#else
    return "GPU support: disabled (built without CUDA)";
#endif
}

std::string Engine::run_batch_analyze(const std::string& argsLine) const {
    const auto args = split_shell_args(argsLine);
    if (args.size() < 2 || args.size() > 6)
        return "[ERROR] Usage: batch_analyze <gpu|cpu|cpu-fresh> <games_file.(txt|pgn|epd)> [ply0|ply1] [threads] [batch_size] [out.(json|jsonl|csv)]";

    GPU::BatchAnalyzeOptions opts;
    opts.mode      = args[0];
    opts.gamesFile = args[1];
    if (args.size() >= 3)
        opts.level = args[2];
    if (args.size() >= 4 && !parse_int_arg(args[3], opts.threads))
        return "[ERROR] Invalid threads count: " + args[3];
    if (args.size() >= 5)
    {
        std::string bsLow = args[4];
        for (char& c : bsLow)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (bsLow == "auto" || bsLow == "0")
        {
#ifdef USE_CUDA
            opts.batchSize = gpuEvaluator->is_available() ? gpuEvaluator->batch_size() : 8192;
#else
            opts.batchSize = 8192;
#endif
        }
        else if (!parse_int_arg(args[4], opts.batchSize))
            return "[ERROR] Invalid batch size: " + args[4];
    }
    if (args.size() >= 6)
        opts.outJsonPath = args[5];

    verify_network();

    GPU::GpuEvaluator* gpuPtr = nullptr;
#ifdef USE_CUDA
    gpuPtr = gpuEvaluator.get();
#endif
    const GPU::BatchAnalyzeResult res = GPU::run_batch_analyze(opts, *network, gpuPtr);
    return GPU::format_batch_analyze_summary(res);
}

const OptionsMap& Engine::get_options() const { return options; }
OptionsMap&       Engine::get_options() { return options; }

std::string Engine::fen() const { return pos.fen(); }

std::optional<PositionSetError> Engine::flip() { return pos.flip(); }

std::string Engine::visualize() const {
    std::stringstream ss;
    ss << pos;
    return ss.str();
}

int Engine::get_hashfull(int maxAge) const { return tt.hashfull(maxAge); }

std::vector<std::pair<usize, usize>> Engine::get_bound_thread_count_by_numa_node() const {
    auto                                 counts = threads.get_bound_thread_count_by_numa_node();
    const NumaConfig&                    cfg    = numaContext.get_numa_config();
    std::vector<std::pair<usize, usize>> ratios;
    NumaIndex                            n = 0;
    for (; n < counts.size(); ++n)
        ratios.emplace_back(counts[n], cfg.num_cpus_in_numa_node(n));
    if (!counts.empty())
        for (; n < cfg.num_numa_nodes(); ++n)
            ratios.emplace_back(0, cfg.num_cpus_in_numa_node(n));
    return ratios;
}

std::string Engine::get_numa_config_as_string() const {
    return numaContext.get_numa_config().to_string();
}

std::string Engine::numa_config_information_as_string() const {
    auto cfgStr = get_numa_config_as_string();
    return "Available processors: " + cfgStr;
}

std::string Engine::thread_binding_information_as_string() const {
    auto              boundThreadsByNode = get_bound_thread_count_by_numa_node();
    std::stringstream ss;
    if (boundThreadsByNode.empty())
        return ss.str();

    bool isFirst = true;

    for (auto&& [current, total] : boundThreadsByNode)
    {
        if (!isFirst)
            ss << ":";
        ss << current << "/" << total;
        isFirst = false;
    }

    return ss.str();
}

std::string Engine::thread_allocation_information_as_string() const {
    std::stringstream ss;

    usize threadsSize = threads.size();
    ss << "Using " << threadsSize << (threadsSize > 1 ? " threads" : " thread");

    auto boundThreadsByNodeStr = thread_binding_information_as_string();
    if (boundThreadsByNodeStr.empty())
        return ss.str();

    ss << " with NUMA node thread binding: ";
    ss << boundThreadsByNodeStr;

    return ss.str();
}
}
