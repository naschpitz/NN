# ANN - Neural Network Library

A C++ neural network library supporting both CPU and GPU (OpenCL) execution.

## Features

- Multi-layer perceptron (MLP) neural networks
- CPU and GPU execution via OpenCL
- Training, predict, and evaluation modes
- Multiple activation functions
- Pure library — accessible entirely via C++ function calls

## Dependencies

- Qt Core and Qt Concurrent
- [OpenCLWrapper](../OpenCLWrapper/) (git submodule, for GPU support)

## Building

ANN is part of the NN monorepo and builds from the repo root:

```bash
./build.sh --release --only ANN        # → build/ANN/
./build.sh --development --only ANN    # → build-dev/ANN/
```

## API Overview

ANN is a pure library — all interaction is through C++ types. There is no built-in file I/O;
the calling application (e.g. [NN-CLI](../NN-CLI/)) handles serialization.

```cpp
#include <ANN_Core.hpp>
#include <ANN_CoreConfig.hpp>
#include <ANN_Sample.hpp>
#include <ANN_SampleProvider.hpp>

// Configure
ANN::CoreConfig<float> config;
config.modeType    = ANN::ModeType::TRAIN;
config.deviceType  = ANN::DeviceType::CPU;
config.numThreads  = 0;   // 0 = use all available CPU cores
config.numGPUs     = 0;   // 0 = use all available GPUs (GPU mode)
config.layersConfig = makeLayersConfig({{784, ANN::ActvFuncType::NONE},
                                         {128, ANN::ActvFuncType::RELU},
                                         { 10, ANN::ActvFuncType::SIGMOID}});
config.trainingConfig.numEpochs    = 100;
config.trainingConfig.batchSize    = 64;
config.trainingConfig.learningRate = 0.01f;

config.testConfig.fetchSize = 128;   // fetch window for test/predict (default: 64)

// Create, train, test, and query
auto core = ANN::Core<float>::makeCore(config);
core->train(samples.size(), ANN::makeSampleProvider(samples));

auto testResult = core->test(testSamples.size(), ANN::makeSampleProvider(testSamples));
// testResult.accuracy, testResult.averageLoss, testResult.numCorrect, ...

const auto& params = core->getParameters();   // weights & biases
const auto& meta   = core->getTrainMetadata();
```

## Activation Functions

| Function | Description |
|----------|-------------|
| `none` | No activation (use for input layer) |
| `relu` | Rectified Linear Unit |
| `sigmoid` | Sigmoid function |
| `tanh` | Hyperbolic tangent |

## Documentation

Comprehensive HTML documentation is available in the [`docs/`](docs/) directory. Open `docs/index.html` in a browser to browse the API reference, architecture overview, mathematical foundations, and GPU implementation details.

## License

See [LICENSE.md](LICENSE.md) for details.
