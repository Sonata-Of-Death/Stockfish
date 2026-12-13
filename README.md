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
`192` LayerStacks) with **bit-exact parity (`0` error vs CPU)** across all
evaluation and search paths.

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
  * **Parent-Delta Batched Sibling Prefetching (`nnue_delta_batch_kernel`)**:
    in `hybrid` and `batch` search modes, eligible interior nodes (`depth >= 3`,
    not in check) collect non-check legal children and evaluate delta updates from
    the parent accumulator in a single GPU wave, storing raw NNUE scores in a
    per-worker direct-mapped 4096-entry Zobrist cache (`GpuEvalCache`).
  * **WDDM-TDR-Safe Time-Sliced Persistent Kernel (`nnue_persistent_worker_kernel`)**:
    in `persistent` mode, `GpuEvaluator` drives bounded `120 ms` slices (`<= 150 ms`
    limit) over pinned zero-copy host ring-buffer slots (`cudaHostAllocMapped`)
    while a search is active, disarming automatically when idle so idle Stockfish
    consumes 0% GPU.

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

  * `hybrid`: CPU incremental search evaluation backed by per-worker parent-delta
    GPU sibling prefetch waves (`nnue_delta_batch_kernel`) and a 4096-entry
    Zobrist cache (`GpuEvalCache`).
  * `persistent`: Evaluates every `Search::Worker::evaluate` call on GPU via the
    time-sliced persistent worker (`GpuEvaluator::evaluate_single_gpu`).
  * `batch`: Batched delta sibling prefetching with Zobrist cache lookup.
  * `cpu`: Disables GPU evaluation paths while keeping the engine ready.

### Custom UCI / CLI Commands

  * `gpuinfo`: Prints detected CUDA devices, compute capability, SM count, VRAM
    usage, network VRAM footprint, active `GPUMode`, and runtime telemetry counters.
  * `gpubench`: Runs a bit-exact CPU-vs-GPU verification check across MLP, FULL,
    and DELTA kernels and measures batched NNUE throughput and latency.
  * `compiler`: Reports compiler details and includes `CUDA` in `Compilation settings`
    when built with `USE_CUDA`.

### Automated GPU Verification Suite

Run the end-to-end verification suite (UCI options, `compiler`, `gpuinfo`,
`gpubench` accuracy, mode switching, `eval` parity, Chess960, and 16-thread
search stress tests):

```bash
python tests/gpu_verify.py build/stockfish.exe
```

## Hardware Verification and Benchmarks

Verified on **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`, 20 SMs, 8123 MiB VRAM,
CUDA 13.5, Windows 11, Intel Core i5-13450HX, MSVC 19.44):

### Bit-Exact Parity vs CPU

  * `gpubench` accuracy (`12` diverse FENs, `44` legal delta children):
    `mlp_max_err=0`, `full_max_err=0`, `delta_max_err=0`.
  * `bench 16 1 12` node-count parity: **`1,539,078` nodes** identically across
    CUDA `cpu` mode, CUDA `hybrid` mode, CUDA `persistent` mode, and CPU-only build.
  * `eval` on `startpos`: identical `+206` internal units (`+0.73` white NNUE,
    `+0.92` white final) across `cpu`, `hybrid`, `persistent`, and `batch`.

### Batched NNUE Throughput (`build/stockfish.exe gpubench`)

| Batch Size | Kernel(s) | Throughput (MEval/s) | Average Latency (us) |
| :--- | :--- | :--- | :--- |
| `64` | MLP / FULL | `0.81` / `0.75` | `78.59` / `85.49` |
| `256` | MLP / FULL | `2.52` / `1.65` | `101.41` / `154.71` |
| `1024` | MLP / FULL | `4.57` / `2.43` | `224.19` / `421.97` |
| `4096` | MLP / FULL | `7.32` / `3.71` | `559.76` / `1105.46` |
| `256` | Parent-Delta | `1.14` | `225.11` |

### Multi-Threaded GPU Execution (`Threads=16`)

  * `bench 64 16 12` (`GPUMode=hybrid`): `20,730,201` nodes searched (`37,006 ms`,
    `560,184 nps`), active GPU compute and VRAM allocation verified via `nvidia-smi`
    with zero WDDM TDR resets.
  * `Threads=16`, `GPUMode=persistent`, `go depth 12`: `432,916` nodes
    (`818,366 nps`, `529 ms`, `bestmove e2e4 ponder e7e6`) with clean GPU worker
    disarm on completion.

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
