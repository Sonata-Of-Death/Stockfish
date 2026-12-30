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
CPU fallback** when no CUDA device/driver is available, `CUDA_VISIBLE_DEVICES=-1`
is set, the GPU is older than `sm_61`, or the binary lacks a kernel image for
the detected GPU (verified with an `sm_89`-only build on RTX 5050; actual
NVIDIA GPUs older than RTX 50-series remain untested). Release `v0.3` ships as a
**single self-contained Windows executable** with `nn-6abd563d6cfa.nnue` embedded,
static CUDA and MSVC runtimes (depending only on `KERNEL32.dll` and
`SHELL32.dll`), and precompiled kernels for `sm_75`, `sm_86`, `sm_89`, and
`sm_120` (`sm_75`/`sm_86`/`sm_89` are included but untested on hardware; `sm_120`
is tested). GPU acceleration on GPUs older than `sm_75` (such as GTX 10 `sm_61`)
requires building from source with `-DCMAKE_CUDA_ARCHITECTURES=<arch>` and CUDA
Toolkit 12.x, as CUDA 13.x dropped `sm_61`/`sm_70`, and is untested.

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
    `CUDA_VISIBLE_DEVICES=-1`, GPUs older than `sm_61` (required for `__dp4a`),
    and missing kernel images (caught during `init()` via `cudaFuncGetAttributes`
    before allocating device resources; verified using an `sm_89`-only
    build without PTX on RTX 5050), clearing `cudaGetLastError()`, switching
    `UseGPU=false` / `GPUMode=cpu`, and falling back to CPU in `eval`, `go`,
    `bench`, and `batch_analyze` (`gpubench` skips). GPU acceleration on
    NVIDIA GPUs older than RTX 50-series requires building from source with
    `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (GTX 10 `sm_61` requires CUDA Toolkit
    12.x and is untested; older physical GPUs have not been tested).

## Files

This distribution of Stockfish consists of the following files:

  * [README.md][readme-link], the file you are currently reading.

  * [Copying.txt][license-link], a text file containing the GNU General Public
    License version 3.

  * [AUTHORS][authors-link], a text file with the list of authors for the project.

  * [src][src-link], a subdirectory containing the full source code, including a
    Makefile that can be used to compile Stockfish on Unix-like systems.

  * a file with the .nnue extension, storing the neural network for the NNUE
    evaluation. Pre-built `v0.1` and `v0.2` Windows binaries require external
    `nn-6abd563d6cfa.nnue` (`132 MiB`) in the same folder. Starting with `v0.3`,
    Windows MSVC CMake builds embed `nn-6abd563d6cfa.nnue` automatically via
    `STOCKFISH_EMBED_NNUE=ON` as a single self-contained executable (no separate
    network download required).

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
`120` for NVIDIA Blackwell / RTX 50-series; use e.g. `86` for Ampere or `89` for Ada).
CUDA Toolkit 13.x supports `sm_75+` (Turing and newer) and dropped `sm_61`/`sm_70`,
so building for GTX 10 (`sm_61`) requires CUDA Toolkit 12.x (untested):

**Windows (Visual Studio 2022 BuildTools + Ninja + CUDA, multi-arch single-file release):**

```powershell
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTOCKFISH_USE_CUDA=ON -DSTOCKFISH_EMBED_NNUE=ON "-DCMAKE_CUDA_ARCHITECTURES=75;86;89;120" && cmake --build build --parallel'
```

Both the CUDA runtime (`CUDA::cudart_static`) and MSVC CRT (`MultiThreaded` /
`/MT`) are statically linked so the resulting Windows executable depends only on
`KERNEL32.dll` and `SHELL32.dll`. When `nn-6abd563d6cfa.nnue` is present in
`src/` or `build/`, `STOCKFISH_EMBED_NNUE=ON` embeds it as Win32 `RCDATA`
resource ID `101`.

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

Place `nn-6abd563d6cfa.nnue` (`132 MiB`, exact size `138,360,528` bytes,
SHA-256 `6abd563d6cfaffd0d648c21bfd0417a90984907ea824c45cf21da6d211a708df`)
alongside the binary (for example in `build/nn-6abd563d6cfa.nnue`):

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
| `GPUMode` | combo | `cpu` | Evaluation mode for search: `cpu`, `hybrid`, `persistent`, or `batch` (`batch_analyze gpu` and `gpubench` still use the GPU when `UseGPU=true`). |
| `GPUBatchSize` | string | `auto` | Adaptive auto-tuned batch size (`auto` or integer `16 .. 16384`). |
| `GPUHybridMinDepth` | spin | `4` | Minimum PV search depth (`1 .. 32`) for hybrid GPU sibling prefetch waves. |
| `GPUHybridMinChildren` | spin | `12` | Minimum non-refresh sibling children (`2 .. 64`) before launching a GPU wave. |
| `GPUHybridRefreshToGPU` | check | `true` | Route genuine double-perspective full accumulator refreshes to GPU in `hybrid` mode. |

  * `hybrid`: Adaptive complexity/batch routing keeping fast incremental
    evaluations on CPU while routing genuine double-refresh nodes and
    high-branching interior sibling waves (`nnue_delta_batch_kernel`) to GPU,
    backed by a lock-free 131,072-entry shared Zobrist cache (`GpuSharedEvalCache`).
  * `persistent`: Evaluates every `Search::Worker::evaluate` call on GPU via the
    16-block time-sliced persistent worker (`GpuEvaluator::evaluate_single_gpu`).
  * `batch`: Batched delta sibling prefetching with `GpuSharedEvalCache` lookup.
  * `cpu`: Disables GPU evaluation paths while keeping the engine ready.

### Custom UCI / CLI Commands

  * `batch_analyze <gpu|cpu|cpu-fresh> <games_file.(txt|pgn|epd)> [ply0|ply1] [threads] [batch_size|auto] [out.(json|jsonl|csv)]`:
    Analyzes thousands of games or EPD positions natively in bulk without
    external Python wrappers. Supports legacy `<game_id>\t<uci_moves>` `.txt`,
    direct `.pgn` (comments, nested RAVs, NAGs, SAN resolution, Standard variant
    filtering), and `.epd` suites, outputting summary `.json`, per-record `.jsonl`,
    or `.csv` (`ply0` static eval or `ply1` blunder/mistake/inaccuracy/ACPL with
    64-bit checksum). Automatically falls back to CPU when no usable CUDA GPU is
    available.
  * `gpuinfo`: Prints detected CUDA devices, compute capability, SM count, WMMA
    support, VRAM usage, network VRAM footprint, active `GPUMode`, `GPUBatchSize`
    (`auto` or `manual`), and live routing telemetry (`cpuEvals`, `gpuEvals`,
    `gpuRefreshEvals`, `gpuBatches`, `cacheHits`, `cacheMisses`, `cacheHitRate%`).
  * `gpubench`: Runs a bit-exact CPU-vs-GPU verification check across MLP, WMMA
    Tensor Core, FULL, DELTA, and Compact kernels, measures batched NNUE
    throughput and latency, and reports the auto-tuned `GPUBatchSize`.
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

## v0.3 Release Highlights

  * **Single-File Standalone Windows Executable**: Embeds
    `nn-6abd563d6cfa.nnue` (`132 MiB`) as a Win32 `RCDATA` resource and links
    static CUDA and MSVC runtimes (`KERNEL32.dll` and `SHELL32.dll` only) — no
    separate network download, CUDA Toolkit, or VC++ Redistributable required.
  * **Multi-Architecture CUDA Fatbinary**: Precompiles cubins and PTX for
    `sm_75`, `sm_86`, `sm_89`, and `sm_120` (RTX 20/30/40/50 and GTX 16) in one
    executable (`134.04 MiB`, `140,549,632` bytes,
    SHA-256 `dc5e9056f851569b0f386f0b5af5887c3ddf086e82f6802f8b004edf5f232ed8`).
    Only `sm_120` (RTX 5050 Laptop) is tested on hardware; `sm_75`, `sm_86`,
    and `sm_89` are included but untested on hardware.
  * **Default `GPUMode` Changed to `cpu`**: Regular single-position search now
    defaults to CPU mode because `hybrid` search is slower than CPU on
    `bench 16 1 12`. `batch_analyze gpu` and `gpubench` still use the GPU by
    default when `UseGPU=true`.
  * **Startup Missing-Kernel-Image Check**: Checks `cudaFuncGetAttributes`
    during `init()` before allocating VRAM so binaries without a matching kernel
    image fall back cleanly to CPU at startup.
  * **Version String**: Reports `Stockfish CUDA v0.3` in UCI output.

## v0.2 Release Highlights

  * **2-Stage Double-Buffered Async CUDA Pool**: `StreamSlot` upgraded with 2
    non-blocking streams and 2-stage pinned host/device staging buffers
    (`StageBuffer`) pipelining batches `>= 1024` across PCIe transfers and kernel
    execution.
  * **Adaptive `GPUBatchSize=auto`**: Micro-benchmarks compact kernel candidates
    capped by SM count and free VRAM on network upload and inside `gpubench`.
  * **Adaptive Complexity/Batch Hybrid Routing**: Adds `GPUHybridMinDepth`,
    `GPUHybridMinChildren`, `GPUHybridRefreshToGPU`, and live `cpuEvals` /
    `gpuEvals` / `gpuRefreshEvals` / `cacheHitRate%` telemetry (replacing Dual-Net
    routing because Stockfish 2026 ships a single unified 132 MiB network
    `nn-6abd563d6cfa.nnue` with no Small Net).
  * **INT8 Tensor Core (WMMA) MLP Path**: Implements `nvcuda::wmma` `m16n16k16`
    (`signed char -> int32_t`, lossless for `[0, 127]` transformed inputs) with
    `wmma_max_err=0` on `sm_75+` and stack counting-sort directly into pinned
    memory (`WMMA-4096: 5.04 MEval/s`). `__dp4a` remains the default path because
    warp-uniform sparse skipping outperforms dense WMMA tiles on sparse 1024-dim
    NNUE activations and provides `< sm_75` compatibility.
  * **Native PGN/EPD & JSONL/CSV Bulk Analysis**: Direct C++ PGN/SAN and EPD
    parsing with structured `.jsonl` and `.csv` outputs inside `batch_analyze`.
  * **CI Matrix & Expanded Parity Suite**: GitHub Actions CI covering Windows
    MSVC CPU-only, Linux GCC/Clang CPU-only, and Linux CUDA (`sm_86` CMake +
    Makefile), plus `18/18` local verification checks including 13 edge-case FENs
    and `perft` verification.

## Hardware Verification and Benchmarks

Verified on **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`, 20 SMs, 8123 MiB VRAM,
WMMA=yes, CUDA 13.5, Windows 11, Intel Core i5-13450HX, MSVC 19.44):

### Cross-GPU Compatibility and Benchmark Matrix

| GPU / Architecture | Compute / Kernels | CUDA | `ply1` Speed (`MEval/s`) | GPU vs 16T CPU | Network VRAM | Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| RTX 5050 Laptop (v0.1 baseline) | `sm_120` (`__dp4a`) | `13.5` | `6.38` (`667.55 ms`) | `1.45x` | `132 MiB` | `0` err |
| RTX 5050 Laptop (v0.2 ref.) | `sm_120` (`__dp4a` + WMMA) | `13.5` | `6.90` (`616.70 ms`) | `1.57x` (vs v0.1 CPU) | `135 MiB` | `0` err |
| **RTX 5050 Laptop (v0.3 5-run median)** | **`sm_120` (`__dp4a` + WMMA)** | **`13.5`** | **`6.80` (`626.03 ms`)** | **`1.76x` (vs same-session CPU)** | **`134 MiB`** | **`0` err** |
| Turing / Ampere / Ada (v0.3 fatbinary) | `sm_75`, `sm_86`, `sm_89` (`__dp4a` + WMMA) | `13.5` | Included (untested) | — | `134 MiB` | Untested |
| Hopper | `sm_90` (`__dp4a` + WMMA) | `12.x / 13.x` | Build from source (untested) | — | `134 MiB` | Untested |
| Pascal / Volta (incl. GTX 10 `sm_61`) | `sm_61`, `sm_70` (`__dp4a` only) | `12.x` req. (dropped in 13.x) | Build from source (untested) | — | `132 MiB` | Untested |
| Older (`< sm_61`) / No GPU | Automatic CPU Fallback | None req. | CPU (`1,694.89 ms` single fallback check) | `1.00x` | `0 MiB` | `0` err |

### Bit-Exact Parity vs CPU

  * `gpubench` accuracy (`18` diverse FENs, `44` legal delta children, `288` tiled
    WMMA FENs): `mlp_max_err=0`, `wmma_max_err=0`, `full_max_err=0`,
    `delta_max_err=0`, `compact_max_err=0 (raw=0, scaled=0)`.
  * `bench 16 1 12` node-count parity: **`1,539,078` nodes** identically across
    all 5 CUDA `hybrid` runs (median `339,302 nps`, `4,536 ms`), all 5 CUDA
    `cpu` runs (median `539,081 nps`, `2,855 ms`), and `CUDA_VISIBLE_DEVICES=-1`
    fallback (`468,089 nps`, `3,288 ms`).
  * `eval` parity: `0` unit diff across `startpos`, `kiwipete`, and 13 edge-case
    FENs (promotions, underpromotions, en passant, partial/no castling, king
    mirroring, endgames, `rule50=90`, dense threats, and Chess960).

### Batched NNUE Kernel Throughput (`standalone_v03/stockfish.exe gpubench`, v0.3)

| Batch Size | Kernel(s) | Throughput (MEval/s) | Average Latency (us) |
| :--- | :--- | :--- | :--- |
| `64` | MLP / FULL / Compact | `0.46` / `0.30` / `0.42` | `138.03` / `214.73` / `150.61` |
| `256` | MLP / FULL / Compact | `1.93` / `1.57` / `1.67` | `132.56` / `162.66` / `153.31` |
| `1024` | MLP / FULL / Compact | `3.58` / `2.04` / `3.32` | `286.01` / `501.04` / `308.32` |
| `4096` | MLP / FULL / Compact | `4.84` / `3.50` / `5.18` | `847.05` / `1169.66` / `790.19` |
| `4096` | INT8 WMMA (`m16n16k16`) | `5.05` | `810.38` |
| `8192` | Compact (auto-tuned default) | **`6.25`** | **`1310.35`** |
| `256` | Parent-Delta | `0.97` | `264.39` |

### All-2,191-Game Bulk Analysis (`batch_analyze` on 2,218 PGN Files, v0.3 Same-Session 5-Run Medians)

The benchmark script evaluates **`2,191` valid Standard chess games** (`27` files
filtered out: `23` non-Standard variants and `4` files with zero moves), covering
`136,698` total plies (`125,812` static evals in `ply0`; `4,256,595` legal child
evals in `ply1`). All v0.3 CPU and GPU runs executed in the same session, 5
alternating paired runs each, from the standalone `stockfish.exe` with no
external `.nnue` file:

| Level & Configuration | Median / Elapsed | Range (5 Runs) | Throughput | Speedup (GPU vs Config) | Checksum |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `ply0` — RTX 5050 GPU (`16T`, `auto`, v0.3 median) | **`31.78 ms`** | `28.90–44.44 ms` | `3.96 MEval/s` | `1.00x` | `0x86ac533cf15f6be9` |
| `ply0` — 16T CPU Incremental (v0.3 median) | `72.23 ms` | `63.43–74.33 ms` | `1.74 MEval/s` | **`2.27x`** | `0x86ac533cf15f6be9` |
| `ply0` — 1T CPU Incremental (v0.1 ref.) | `464.24 ms` | — | `0.27 MEval/s` | `14.61x` | `0x86ac533cf15f6be9` |
| `ply0` — 16T CPU Fresh-Position (v0.1 ref.) | `13,255.51 ms` | — | `0.0095 MEval/s` | `417.10x` | `0x86ac533cf15f6be9` |
| `ply1` — RTX 5050 GPU (`16T`, `auto`, v0.3 median) | **`626.03 ms`** | `617.69–635.15 ms` | `6.80 MEval/s` | `1.00x` | `0x00ec386360117f09` |
| `ply1` — 16T CPU Incremental (v0.3 median) | `1,104.79 ms` | `1,100.55–1,154.55 ms` | `3.85 MEval/s` | **`1.76x`** | `0x00ec386360117f09` |
| `ply1` — No-GPU Fallback (`CUDA_VISIBLE_DEVICES=-1`, single check) | `1,694.89 ms` | — | `2.51 MEval/s` | `2.71x` | `0x00ec386360117f09` |
| `ply1` — Official SF19 (`100g` via 16 UCI pipes, `depth 1`, v0.2 ref.) | `1,627.94 ms` (`~35.67 s` extrap.) | — | — | `~57.0x` | (`nn-1a298aa575a0`) |
| `ply1` — 16T CPU Fresh-Position (v0.1 ref.) | `402,746.39 ms` | — | `0.0106 MEval/s` | `643.33x` | `0x00ec386360117f09` |

Across all `2,191` games in `ply1`, GPU, CPU incremental, and
`CUDA_VISIBLE_DEVICES=-1` fallback produced identical tactical counts (`57,239`
blunders, `15,331` mistakes, `11,205` inaccuracies, `50,696,706` total CPL,
`370.8665` ACPL). On `bench 16 1 12` (5 alternating paired runs, `1,539,078`
nodes exact), `GPUMode=hybrid` median was `4,536 ms` (`339,302 nps`) vs
`GPUMode=cpu` median `2,855 ms` (`539,081 nps`, `0.63x`). In a 5-pair
fresh-process alternating `ply1` check (fixed batch `8192`) against `v0.2`,
`v0.3` matched `v0.2` (`626.11 ms` vs `629.22 ms` median; process wall median
`1,421 ms` vs `1,471 ms`).

### Visual Benchmark Charts

![Bulk Analysis Elapsed Time (2,191 Games)](docs/charts/total_time.png)

![NNUE Evaluation Throughput (Kernel and End-to-End)](docs/charts/throughput.png)

![Blunder Counts and Bit-Exact Parity Matrix](docs/charts/blunders_parity.png)

![No-GPU and CPU-Only Fallback Proof](docs/charts/fallback_proof.png)

### Automated Verification (`tests/gpu_verify.py`)

  * `18/18` checks passing (`[PASS]`), covering UCI options (`GPUBatchSize=auto`,
    `GPUHybrid*`), `compiler`, `gpuinfo`, `gpubench` (MLP/WMMA/FULL/Delta/Compact
    `0` error), 13 edge-case FENs, `perft` (`startpos` & `kiwipete`), direct
    PGN/EPD + JSONL/CSV `batch_analyze`, hybrid telemetry, Chess960, 16-thread
    search stress tests, and `CUDA_VISIBLE_DEVICES=-1` automatic CPU fallback
    with exact `1,539,078` `bench` parity.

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
