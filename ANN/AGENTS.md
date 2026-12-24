# ANN — Feedforward Neural Network Library

C++ feedforward (MLP) library with CPU and GPU (OpenCL) backends. Pure library — no file I/O; callers (NN-CLI, NN-Server) handle serialization.

## Build & tests

From the repo root, `./build.sh --only ANN`; see the root
[AGENTS.md](../AGENTS.md#build) for profiles, Qt6 kit and the test binary table.

Tests cover: CPU basic, GPU basic, features, exact numerical matching, serialization.

## Architecture

- `Core` (abstract) → `CoreCPU` / `CoreGPU` (concrete backends)
- Each backend uses its own `QThreadPool` per-core — never a shared global pool
- `CoreCPUWorker` / `CoreGPUWorker` handle the actual compute
- GPU paths use `ANN_GPUBufferManager` and `ANN_GPUKernelBuilder` for OpenCL buffer/kernel lifecycle
- Dense layers (fully-connected) inside CNN reuse ANN's per-sample API

## Gotchas

- `numThreads = 0` means "use all cores"; `numGPUs = 0` means "use all GPUs"
- ANN handles dense (fully-connected) layers; CNN wraps ANN for its dense head
- No built-in serialization — model save/load is NN-CLI/NN-Server's responsibility
