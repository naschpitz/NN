# NN

A C++20 + Qt6 + OpenCL neural-network monorepo: feedforward (ANN) and
convolutional (CNN) libraries with CPU and GPU backends, a command-line tool
(NN-CLI), and an HTTP inference server (NN-Server).

## Layout

```
ANN/            Feedforward ANN library (CPU + GPU). Leaf dependency.
CNN/            Convolutional library; depends on ANN.
Common/         Header-only shared config/result structs (NN_Common INTERFACE lib).
NN-CLI/         CLI: train / predict / test / calibrate.
NN-Server/      HTTP inference server (QTcpServer) over a thread-safe CorePool.
ANN/extern/OpenCLWrapper   OpenCL abstraction (git submodule).
CNN/extern/OpenCLWrapper   OpenCL abstraction (git submodule).
```

ANN and CNN consume OpenCLWrapper directly (each carries it under `extern/`);
NN-CLI and NN-Server get it transitively. Dependency order:
**OpenCLWrapper → ANN → CNN → {NN-CLI, NN-Server}**.

## Prerequisites

- A C++20 compiler (GCC ≥ 11 or Clang ≥ 12)
- CMake ≥ 3.14
- **Qt6** (Core, Concurrent; NN-Server also Network)
- **OpenCL** ICD + headers, plus a working GPU driver/runtime for the GPU paths
- **ncurses (wide)** for the NN-CLI training UI
- *Optional:* tcmalloc — NN-CLI links it if present (lower RSS under heavy augmentation)

Install on common systems:

| OS | Command |
|----|---------|
| Debian/Ubuntu | `sudo apt install build-essential cmake qt6-base-dev ocl-icd-opencl-dev libncurses-dev libgoogle-perftools-dev` |
| Fedora | `sudo dnf install gcc-c++ cmake qt6-qtbase-devel ocl-icd-devel ncurses-devel gperftools-devel` |
| Arch | `sudo pacman -S base-devel cmake qt6-base ocl-icd ncurses gperftools` |
| macOS | `brew install cmake qt6 ncurses gperftools` (OpenCL ships with macOS) |

A distro/Homebrew Qt6 installs onto CMake's default search paths, so the build
needs **no extra configuration**. If your Qt6 lives somewhere non-standard, point
CMake at it — see [Build](#build) below.

## Install NN-Server

NN-Server has an interactive installer that clones the monorepo, builds the
server, interviews you for its `config.json`, and optionally sets up a systemd
service — all from a one-liner:

```bash
curl -fsSL https://raw.githubusercontent.com/naschpitz/NN/main/NN-Server/install.sh | bash
```

Re-running the one-liner detects an existing install (via a state file under
`~/.config/nn-server/`) and offers to update when a newer release tag exists.
See [NN-Server/README.md](NN-Server/README.md#install) for details.

## Build

The monorepo builds from the repo root into a single build directory:

- `build-dev/` — Debug (`./build.sh`, default)
- `build/` — Release (`./build.sh --release`)

The two profiles keep dev iteration from clobbering a release executable that
may be mid-training.

```bash
git clone <repo-url> NN && cd NN
git submodule update --init --recursive   # OpenCLWrapper under each component's extern/
./build.sh                                 # Debug, all components → build-dev/
./build.sh --release                       # Release, all components → build/
```

`build.sh` is the single build entry point. It configures the root
`CMakeLists.txt` (ANN, CNN, NN-CLI and NN-Server) and builds every target in the
selected profile. The Qt6 kit is read once at the root and inherited by every
component — there is no per-component copy to maintain.

### Qt6 kit

If Qt6 is on CMake's default search paths (distro/Homebrew `qt6-base-dev`), no
extra configuration is needed. For a custom Qt6 — including the static kit used
for shipping — create the git-ignored root **`CMakeUserPresets.json`** with
`static` and/or `shared` presets, then select one with `--static` (default when
the file exists) or `--shared`:

```bash
./build.sh --release --static
./build.sh --development --shared
```

Create it once with your kit locations:

```json
{
  "version": 3,
  "cmakeMinimumRequired": { "major": 3, "minor": 21 },
  "configurePresets": [
    { "name": "static", "binaryDir": "${sourceDir}/build",
      "cacheVariables": { "CMAKE_PREFIX_PATH": "/path/to/Qt6-static", "CMAKE_BUILD_TYPE": "Release" } },
    { "name": "shared", "binaryDir": "${sourceDir}/build",
      "cacheVariables": { "CMAKE_PREFIX_PATH": "/path/to/Qt6-shared", "CMAKE_BUILD_TYPE": "Release" } }
  ],
  "buildPresets": [
    { "name": "static", "configurePreset": "static" },
    { "name": "shared", "configurePreset": "shared" }
  ]
}
```

### Flags

| Flag | Effect |
|---|---|
| `--development` | Debug into `build-dev/` (default) |
| `--release` | Release into `build/` |
| `--static` / `--shared` | Select the Qt6 configure preset from `CMakeUserPresets.json` |
| `--only <component>` | Build one component plus its dependencies: `ANN`, `CNN`, `NN-CLI` or `NN-Server` |

Examples:

```bash
./build.sh --release --only NN-CLI
./build.sh --release --only NN-Server
```

`--only` maps to the root `BUILD_ANN`, `BUILD_CNN`, `BUILD_NN_CLI` and
`BUILD_NN_SERVER` toggles (all `ON` by default). For a custom CMake invocation,
configure from the repo root, e.g. `cmake -S . -B build -DBUILD_NN_SERVER=OFF`
and build with `cmake --build build --target NN-CLI`.

A *static* Qt6 kit yields a self-contained binary (no runtime Qt dependency) —
good for shipping, but a static kit isn't a stock package. *Shared* Qt6 is the
lower-friction choice for development; it must be present at runtime.

## Tests

Each component builds a test executable under the root build tree (no CTest
wiring):

| Component | Binary | Notes |
|-----------|--------|-------|
| ANN | `build/ANN/test_ann` | |
| CNN | `build/CNN/test_cnn` | |
| NN-CLI | `build/NN-CLI/test_nncli` | pass `--full` to include the long MNIST train/test cases |
| NN-Server | `build/NN-Server/test_endpoints`, `build/NN-Server/test_logger` | |

Use `build-dev/` instead of `build/` for a development build. Run a test binary
directly from the repo root, e.g. `./build/NN-CLI/test_nncli`.

### Pre-push hook

Pushing runs `scripts/run-tests.sh` through `.beads/hooks/pre-push`. The gate builds
the Release profile and runs the tests, aborting the push on failure. GPU-dependent
suites (ANN, CNN and NN-Server endpoints) are skipped with a message when no OpenCL
platform/device is available; the NN-CLI quick tests and NN-Server logger tests always
run.
