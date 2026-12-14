<div align="center">

  [![Stockfish][stockfish128-logo]][website-link]

  <h3>Stockfish</h3>

  A free and strong UCI chess engine.
  <br>
  <strong>[Explore Stockfish docs »][wiki-link]</strong>
  <br>
  <br>
  [Report bug][issue-link]
  ·
  [Open a discussion][discussions-link]
  ·
  [Discord][discord-link]
  ·
  [Blog][website-blog-link]

  [![Build][build-badge]][build-link]
  [![License][license-badge]][license-link]
  <br>
  [![Release][release-badge]][release-link]
  [![Commits][commits-badge]][commits-link]
  <br>
  [![Website][website-badge]][website-link]
  [![Fishtest][fishtest-badge]][fishtest-link]
  [![Discord][discord-badge]][discord-link]

</div>

## Overview

[Stockfish][website-link] is a **free and strong UCI chess engine** derived from
Glaurung 2.1 that analyzes chess positions and computes the optimal moves.

This fork ([Sonata-Of-Death/Stockfish](https://github.com/Sonata-Of-Death/Stockfish))
adds **NVIDIA CUDA GPU-accelerated NNUE evaluation** for Stockfish's
`K32H3 + FullThreats + PP_3Wide` NNUE architecture (`L1=1024`, `L2=32`, `L3=32`,
`192` LayerStacks) with **bit-exact parity (`0` error vs CPU)**, specialized for
**high-throughput multi-game bulk analysis (`batch_analyze`)** with **automatic
CPU fallback** when no `sm_61+` CUDA device is available.

Stockfish **does not include a graphical user interface** (GUI) that is required
to display a chessboard and to make it easy to input moves. These GUIs are
developed independently from Stockfish and are available online. **Read the
documentation for your GUI** of choice for information about how to use
Stockfish with it.

See also the Stockfish [documentation][wiki-usage-link] for further usage help.

## CUDA GPU Architecture

The CUDA backend (`src/gpu/` and `src/nnue/nnue_raw_weights.h`) mirrors Stockfish's
quantized integer NNUE arithmetic in CUDA C++ without host SIMD dependencies:

  * **Unpermuted Weight Upload**: `Eval::NNUE::Network::export_raw_weights`
    reverses host SIMD weight/bias permutations (`WideningPairOrder` and
    `PackusEpi16Order`) during upload to VRAM (`138,359,664` bytes for
    `nn-6abd563d6cfa.nnue`) while keeping `Eval::NNUE::Network` trivially copyable
    for NUMA shared memory.
  * **Warp-Per-Position `__dp4a` INT8 MLP (`nnue_mlp_warp_kernel`)**: 32-lane
    warp propagation across `fc_0`, `fc_1`, and `fc_2` using warp-uniform sparse
    input skipping, `__dp4a` INT8 dot products, `SqrClippedReLU` / `ClippedReLU`,
    skip connections, and exact integer scaling.
  * **Full GPU FeatureTransformer + MLP (`nnue_full_eval_kernel`)**: 128-thread
    block evaluation accumulating PSQ, threat, and pawn-pair weights directly from
    VRAM into shared memory followed by pairwise clamping and warp-0 MLP inference.
  * **Compact On-GPU NNUE Kernel (`nnue_compact_eval_kernel`)**: takes an
    80-byte `GpuCompactPosition` struct from host workers, constructs bitboards
    via `__ballot_sync` across 64 square-mapped threads, extracts `K32H3`,
    `PP_3Wide`, and `FullThreats` features directly on the GPU, accumulates both
    perspectives with vectorized 128-bit `int4` (`LDG.E.128`) loads, and runs
    warp `__dp4a` MLP + `scale_evaluation`.
  * **Multi-Game Bulk Analyzer (`src/gpu/gpu_batch_analyzer.cpp`)**: drives
    16 CPU threads to replay/generate legal moves from PGN/UCI game suites and
    dispatch `8192`-position batches across a lock-free **16-stream CUDA pool**
    (`CUDA_STREAM_POOL_SIZE = 16`) for `ply0` static and `ply1` tactical
    blunder/ACPL analysis.
  * **Parent-Delta Batched Sibling Prefetching (`nnue_delta_batch_kernel`)**:
    in `hybrid` and `batch` search modes, high-value interior nodes
    (`(PvNode && depth >= 4) || (!cutNode && depth >= 6)` with `>= 12`
    non-refresh children) evaluate delta updates from the parent accumulator in
    one GPU wave and store raw NNUE scores in a lock-free 131,072-entry shared
    atomic Zobrist cache (`GpuSharedEvalCache`).
  * **WDDM-TDR-Safe Time-Sliced Persistent Kernel (`nnue_persistent_worker_kernel`)**:
    in `persistent` mode, `GpuEvaluator` runs `16` parallel CUDA blocks across
    bounded `120 ms` slices (`<= 150 ms` limit) over pinned zero-copy host
    ring-buffer slots (`cudaHostAllocMapped`) while a search is active,
    disarming automatically when idle so idle Stockfish consumes 0% GPU.
  * **Automatic CPU Fallback**: gracefully handles missing CUDA drivers,
    `CUDA_VISIBLE_DEVICES=-1`, and GPUs older than `sm_61` (required for
    `__dp4a`), clearing `cudaGetLastError()`, switching `UseGPU=false` /
    `GPUMode=cpu`, and falling back to 16-thread CPU in `eval`, `go`, `bench`,
    and `batch_analyze`.

## Files

This distribution of Stockfish consists of the following files:

  * [README.md][readme-link], the file you are currently reading.

  * [Copying.txt][license-link], a text file containing the GNU General Public
    License version 3.

  * [AUTHORS][authors-link], a text file with the list of authors for the project.

  * [src][src-link], a subdirectory containing the full source code, including a
    Makefile that can be used to compile Stockfish on Unix-like systems.

  * a file with the .nnue extension, storing the neural network for the NNUE
    evaluation. Binary distributions will have this file embedded.

## Contributing

__See [Contributing Guide](CONTRIBUTING.md).__

### Donating hardware

Improving Stockfish requires a massive amount of testing. You can donate your
hardware resources by installing the [Fishtest Worker][worker-link] and viewing
the current tests on [Fishtest][fishtest-link].

### Improving the code

In the [chessprogramming wiki][programming-link], many techniques used in
Stockfish are explained with a lot of background information.
The [section on Stockfish][programmingsf-link] describes many features
and techniques used by Stockfish. However, it is generic rather than
focused on Stockfish's precise implementation.

The engine testing is done on [Fishtest][fishtest-link].
If you want to help improve Stockfish, please read this [guideline][guideline-link]
first, where the basics of Stockfish development are explained.

Discussions about Stockfish take place these days mainly in the Stockfish
[Discord server][discord-link]. This is also the best place to ask questions
about the codebase and how to improve it.

## Compiling Stockfish

### CMake with NVIDIA CUDA (Windows & Linux)

CMake 3.24+ and CUDA Toolkit (12.x / 13.x with `nvcc`) are required for GPU builds.
Set `-DCMAKE_CUDA_ARCHITECTURES` to match your GPU compute capability (defaults to
`120` for NVIDIA Blackwell / RTX 50-series; use e.g. `86` for Ampere or `89` for Ada):

**Windows (Visual Studio 2022 BuildTools + Ninja + CUDA):**

```powershell
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTOCKFISH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build --parallel'
```

**Linux (GCC/Clang + Ninja/Make + CUDA):**

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTOCKFISH_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --parallel
```

**CPU-Only Fallback (zero CUDA dependencies):**

```bash
cmake -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTOCKFISH_USE_CUDA=OFF
cmake --build build-cpu --parallel
```

### Downloading the Default NNUE Network

Place `nn-6abd563d6cfa.nnue` (exact size `138,360,528` bytes) alongside the
binary (for example in `build/nn-6abd563d6cfa.nnue`):

```bash
curl -L -o build/nn-6abd563d6cfa.nnue https://data.stockfishchess.org/nn/nn-6abd563d6cfa.nnue
```

### Makefile (Unix-like Systems)

Stockfish has support for 32 or 64-bit CPUs, certain hardware instructions,
big-endian machines such as Power PC, and other platforms.

```bash
cd src
make -j build ARCH=x86-64-avx2 cuda=yes CUDA_ARCH=120
```

For a standard CPU-only profile build:

```bash
cd src
make -j profile-build
```

Detailed compilation instructions for all platforms can be found in our
[documentation][wiki-compile-link]. Our wiki also has information about
the [UCI commands][wiki-uci-link] supported by Stockfish.

## UCI GPU Options and Commands

### UCI Options (when built with `USE_CUDA`)

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `UseGPU` | check | `true` (if GPU ready) | Enable or disable CUDA GPU evaluation at runtime. |
| `GPUDevice` | spin | `0` | Select CUDA device index (`0 .. deviceCount - 1`) and upload NNUE weights. |
| `GPUMode` | combo | `hybrid` | Evaluation mode: `hybrid`, `persistent`, `batch`, or `cpu`. |
| `GPUBatchSize` | spin | `256` | Maximum child batch size (`16 .. 4096`) for GPU delta prefetch waves. |

  * `hybrid`: CPU incremental search evaluation backed by parent-delta GPU
    sibling prefetch waves (`nnue_delta_batch_kernel`) and a lock-free
    131,072-entry shared Zobrist cache (`GpuSharedEvalCache`).
  * `persistent`: Evaluates every `Search::Worker::evaluate` call on GPU via the
    16-block time-sliced persistent worker (`GpuEvaluator::evaluate_single_gpu`).
  * `batch`: Batched delta sibling prefetching with `GpuSharedEvalCache` lookup.
  * `cpu`: Disables GPU evaluation paths while keeping the engine ready.

### Custom UCI / CLI Commands

  * `batch_analyze <gpu|cpu|cpu-fresh> <games_file> [ply0|ply1] [threads] [batch_size] [out_json]`:
    Analyzes thousands of games from a `<game_id>\t<uci_moves>` file in bulk
    (`ply0` static eval or `ply1` full legal-reply blunder/mistake/inaccuracy/ACPL
    analysis with 64-bit evaluation checksum). Automatically falls back to CPU
    when no usable CUDA GPU is available.
  * `gpuinfo`: Prints detected CUDA devices, compute capability, SM count, VRAM
    usage, network VRAM footprint, active `GPUMode`, and runtime telemetry counters.
  * `gpubench`: Runs a bit-exact CPU-vs-GPU verification check across MLP, FULL,
    DELTA, and Compact kernels and measures batched NNUE throughput and latency.
  * `compiler`: Reports compiler details and includes `CUDA` in `Compilation settings`
    when built with `USE_CUDA`.

### Automated GPU Verification & Multi-Game Benchmarks

Run the end-to-end verification suite (UCI options, `compiler`, `gpuinfo`,
`gpubench` accuracy, mode switching, `eval` parity, `batch_analyze` parity,
Chess960, 16-thread search stress tests, and `CUDA_VISIBLE_DEVICES=-1` fallback):

```bash
python tests/gpu_verify.py build/stockfish.exe
```

Run the full multi-game PGN benchmark suite (converts PGN games, benchmarks
`ply0` and `ply1` GPU vs CPU incremental vs CPU-fresh vs Official Stockfish,
verifies No-GPU fallback, and generates PNG charts + report):

```bash
python tests/benchmark_2218_games.py --pgn-dir "<path-to-pgn-folder>"
```

## Hardware Verification and Benchmarks

Verified on **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`, 20 SMs, 8123 MiB VRAM,
CUDA 13.5, Windows 11, Intel Core i5-13450HX, MSVC 19.44):

### Bit-Exact Parity vs CPU

  * `gpubench` accuracy (`18` diverse FENs, `44` legal delta children):
    `mlp_max_err=0`, `full_max_err=0`, `delta_max_err=0`,
    `compact_max_err=0 (raw=0, scaled=0)`.
  * `bench 16 1 12` node-count parity: **`1,539,078` nodes** identically across
    CUDA `hybrid` (`511,151 nps`), CUDA `cpu` (`780,465 nps`),
    `CUDA_VISIBLE_DEVICES=-1` fallback (`784,843 nps`), and CPU-only build
    (`773,794 nps`).
  * `eval` parity: identical `+206` (`startpos`), `-561` (`kiwipete`), and
    `+14` (`endgame`) internal units across `hybrid`, `persistent`, `cpu`,
    `CUDA_VISIBLE_DEVICES=-1`, and `build-cpu`.

### Batched NNUE Kernel Throughput (`build/stockfish.exe gpubench`)

| Batch Size | Kernel(s) | Throughput (MEval/s) | Average Latency (us) |
| :--- | :--- | :--- | :--- |
| `64` | MLP / FULL / Compact | `0.55` / `0.55` / `0.62` | `115.85` / `116.28` / `103.77` |
| `256` | MLP / FULL / Compact | `1.83` / `1.57` / `2.05` | `139.63` / `162.61` / `124.74` |
| `1024` | MLP / FULL / Compact | `3.91` / `2.44` / `4.61` | `261.94` / `419.99` / `222.03` |
| `4096` | MLP / FULL / Compact | `6.90` / `3.56` / `5.97` | `593.31` / `1150.26` / `685.88` |
| `8192` | Compact | `5.71` | `1434.25` |
| `256` | Parent-Delta | `1.34` | `191.02` |

### All-2,191-Game Bulk Analysis (`batch_analyze` on 2,218 PGN Files)

The benchmark script (`tests/benchmark_2218_games.py`) scans `2,218` `.pgn` files
and evaluates **`2,191` valid Standard chess games** (`27` files filtered out:
`23` non-Standard variants and `4` files with zero moves), covering `136,698` total
plies (`125,812` static evals in `ply0`; `4,256,595` legal child evals in `ply1`):

| Level & Configuration | Elapsed | Throughput | Speedup (GPU vs Config) | Checksum |
| :--- | ---: | ---: | ---: | :--- |
| `ply0` — RTX 5050 GPU (`16T`, `B8192`) | **`32.50 ms`** | `3.87 MEval/s` (`67,423 games/s`) | `1.00x` | `0x86ac533cf15f6be9` |
| `ply0` — No-GPU Fallback (`CUDA_VISIBLE_DEVICES=-1`, `16T`) | `63.83 ms` | `1.97 MEval/s` | `1.96x` | `0x86ac533cf15f6be9` |
| `ply0` — 16T CPU Incremental | `64.64 ms` | `1.95 MEval/s` | `1.99x` | `0x86ac533cf15f6be9` |
| `ply0` — 1T CPU Incremental | `464.24 ms` | `0.27 MEval/s` | `14.29x` | `0x86ac533cf15f6be9` |
| `ply0` — 16T CPU Fresh-Position | `13,255.51 ms` | `0.0095 MEval/s` | `407.91x` | `0x86ac533cf15f6be9` |
| `ply1` — RTX 5050 GPU (`16T`, `B8192`, `530` batches) | **`667.55 ms`** | `6.38 MEval/s` (`3,282 games/s`) | `1.00x` | `0x00ec386360117f09` |
| `ply1` — 16T CPU Incremental | `965.28 ms` | `4.41 MEval/s` | `1.45x` | `0x00ec386360117f09` |
| `ply1` — No-GPU Fallback (`CUDA_VISIBLE_DEVICES=-1`, `16T`) | `991.40 ms` | `4.29 MEval/s` | `1.49x` | `0x00ec386360117f09` |
| `ply1` — Native CPU-Only Build (`CUDA=OFF`, `16T`) | `1,025.40 ms` | `4.15 MEval/s` | `1.54x` | `0x00ec386360117f09` |
| `ply1` — Official SF19 (`100g` via 16 UCI pipes, `depth 1`) | `1,627.94 ms` (`~35.67 s` extrap.) | — | `~53.4x` | (`nn-1a298aa575a0`) |
| `ply1` — 16T CPU Fresh-Position | `402,746.39 ms` | `0.0106 MEval/s` | `603.32x` | `0x00ec386360117f09` |

Across all `2,191` games in `ply1`, GPU, CPU incremental, CPU fresh-position,
`CUDA_VISIBLE_DEVICES=-1` fallback, and CPU-only build produced identical
tactical counts (`57,239` blunders, `15,331` mistakes, `11,205` inaccuracies,
`50,696,706` total CPL, `370.8665` ACPL) while RTX 5050 reached `100.0%` peak
GPU utilization (`39.09%` average, `2,514 MiB` peak VRAM) via `nvidia-smi`.

### Visual Benchmark Charts

![Bulk Analysis Elapsed Time (2,191 Games)](docs/charts/total_time.png)

![NNUE Evaluation Throughput (Kernel and End-to-End)](docs/charts/throughput.png)

![Blunder Counts and Bit-Exact Parity Matrix](docs/charts/blunders_parity.png)

![No-GPU and CPU-Only Fallback Proof](docs/charts/fallback_proof.png)

### Automated Verification (`tests/gpu_verify.py`)

  * `13/13` checks passing (`[PASS]`), including `CUDA_VISIBLE_DEVICES=-1`
    fallback (`Active GPU ready: no (CPU fallback active)`, `UseGPU=false`,
    `GPUMode=cpu`, exact `1,539,078` `bench` parity, and `batch_analyze gpu`
    falling back to CPU seamlessly).

## Terms of use

Stockfish is free and distributed under the
[**GNU General Public License version 3**][license-link] (GPL v3). Essentially,
this means you are free to do almost exactly what you want with the program,
including distributing it among your friends, making it available for download
from your website, selling it (either by itself or as part of some bigger
software package), or using it as the starting point for a software project of
your own.

The only real limitation is that whenever you distribute Stockfish in some way,
you MUST always include the license and the full source code (or a pointer to
where the source code can be found) to generate the exact binary you are
distributing. If you make any changes to the source code, these changes must
also be made available under GPL v3.

## Acknowledgements

Stockfish uses neural networks trained on [data provided by the Leela Chess Zero
project][lc0-data-link], which is made available under the [Open Database License][odbl-link] (ODbL).


[authors-link]:       https://github.com/official-stockfish/Stockfish/blob/master/AUTHORS
[build-link]:         https://github.com/official-stockfish/Stockfish/actions/workflows/stockfish.yml
[commits-link]:       https://github.com/official-stockfish/Stockfish/commits/master
[discord-link]:       https://discord.gg/GWDRS3kU6R
[issue-link]:         https://github.com/official-stockfish/Stockfish/issues/new?assignees=&labels=&template=BUG-REPORT.yml
[discussions-link]:   https://github.com/official-stockfish/Stockfish/discussions/new
[fishtest-link]:      https://tests.stockfishchess.org/tests
[guideline-link]:     https://github.com/official-stockfish/fishtest/wiki/Creating-my-first-test
[license-link]:       https://github.com/official-stockfish/Stockfish/blob/master/Copying.txt
[programming-link]:   https://www.chessprogramming.org/Main_Page
[programmingsf-link]: https://www.chessprogramming.org/Stockfish
[readme-link]:        https://github.com/official-stockfish/Stockfish/blob/master/README.md
[release-link]:       https://github.com/official-stockfish/Stockfish/releases/latest
[src-link]:           https://github.com/official-stockfish/Stockfish/tree/master/src
[stockfish128-logo]:  https://stockfishchess.org/images/logo/icon_128x128.png
[uci-link]:           https://backscattering.de/chess/uci/
[website-link]:       https://stockfishchess.org
[website-blog-link]:  https://stockfishchess.org/blog/
[wiki-link]:          https://github.com/official-stockfish/Stockfish/wiki
[wiki-compile-link]:  https://github.com/official-stockfish/Stockfish/wiki/Compiling-from-source
[wiki-uci-link]:      https://github.com/official-stockfish/Stockfish/wiki/UCI-&-Commands
[wiki-usage-link]:    https://github.com/official-stockfish/Stockfish/wiki/Download-and-usage
[worker-link]:        https://github.com/official-stockfish/fishtest/wiki/Running-the-worker
[lc0-data-link]:      https://storage.lczero.org/files/training_data
[odbl-link]:          https://opendatacommons.org/licenses/odbl/odbl-10.txt

[build-badge]:        https://img.shields.io/github/actions/workflow/status/official-stockfish/Stockfish/stockfish.yml?branch=master&style=for-the-badge&label=stockfish&logo=github
[commits-badge]:      https://img.shields.io/github/commits-since/official-stockfish/Stockfish/latest?style=for-the-badge
[discord-badge]:      https://img.shields.io/discord/435943710472011776?style=for-the-badge&label=discord&logo=Discord
[fishtest-badge]:     https://img.shields.io/website?style=for-the-badge&down_color=red&down_message=Offline&label=Fishtest&up_color=success&up_message=Online&url=https%3A%2F%2Ftests.stockfishchess.org%2Ftests%2Ffinished
[license-badge]:      https://img.shields.io/github/license/official-stockfish/Stockfish?style=for-the-badge&label=license&color=success
[release-badge]:      https://img.shields.io/github/v/release/official-stockfish/Stockfish?style=for-the-badge&label=official%20release
[website-badge]:      https://img.shields.io/website?style=for-the-badge&down_color=red&down_message=Offline&label=website&up_color=success&up_message=Online&url=https%3A%2F%2Fstockfishchess.org
