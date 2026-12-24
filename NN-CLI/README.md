# NN-CLI

A command-line interface for training, testing, and predicting with Neural Networks (ANN and CNN).

The network type is **auto-detected** from the configuration file: if the config contains a `"layers"` key, it is treated as an ANN; otherwise as a CNN.

## Building

NN-CLI is part of the NN monorepo and builds from the repo root:

```bash
./build.sh --release --only NN-CLI        # → build/NN-CLI/
./build.sh --development --only NN-CLI    # → build-dev/NN-CLI/
```

## Usage

```bash
# Training (mode, device, inputType and train.samples can come from the config)
NN-CLI --model <config_file> [--log-level info]

# Training with an external validation manifest override
NN-CLI --model <config_file> --val-samples <val_manifest.json>

# Running predict
NN-CLI --model-package <model_file.nnmodel> --mode predict --input <input_file> [options]

# Testing/evaluation (test.samples can come from the package config; --mode test is still required)
NN-CLI --model-package <model_file.nnmodel> --mode test [options]
```

`--mode`, `--device`, `--input-type` and `--output-type` are optional overrides when the config supplies
the corresponding value. For test mode the package config was trained with `mode: "train"`, so
`--mode test` is still required.

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--model` | | Path to model architecture JSON file (required for train mode) |
| `--model-package` | | Path to trained model package (required for predict, test, calibrate modes) |
| `--mode` | `-m` | Mode: `train`, `predict`, `test`, or `calibrate` (overrides config file) |
| `--device` | `-d` | Device: `cpu` or `gpu` (overrides config file) |
| `--input` | `-i` | Path to JSON file with input values (predict mode) |
| `--input-type` | | Input data type: `vector` or `image` (overrides config file) |
| `--samples` | `-s` | Path to JSON file with samples (train/test modes; overrides config `train.samples` / `test.samples`) |
| `--val-samples` | | Path to external validation manifest JSON (train mode only). Overrides `train.validation.samples` and enables external validation |
| `--idx-data` | | Path to IDX3 data file (alternative to `--samples`) |
| `--idx-labels` | | Path to IDX1 labels file (requires `--idx-data`) |
| `--output` | `-o` | Output directory for artifacts (default: `<input or chosen samples manifest>/output`). Holds `trained_*.nnmodel`, `predict_*.json`, `test_*.json`, `threshold.json` |
| `--output-type` | | Output data type: `vector` or `image` (overrides config file) |
| `--log-level` | `-l` | Log level: `quiet`, `error`, `warning`, `info`, `debug` (default: `error`) |
| `--gpu-profile` | | Enable OpenCL GPU kernel profiling (adds ~12% overhead) |
| `--id-images` | | Path to directory of in-distribution images (calibrate mode, required) |
| `--ood-dir` | | Path to out-of-distribution images directory (calibrate mode, optional) |
| `--id-sample-count` | | Number of ID samples for calibration (default: 500) |
| `--ood-sample-count` | | Number of OOD samples for calibration (default: 1500) |
| `--id-percentile` | | ID percentile for threshold (default: 95) |
| `--no-fetch` | | Disable auto-download of OOD datasets (calibrate mode) |
| `--help` | `-h` | Show help message |

### Modes

- **train**: Train a neural network using `--model` (architecture JSON) and samples, outputs a trained model file. Samples come from `--samples`/`--idx-data`, or from the config's `train.samples` fallback. An external validation manifest can be supplied with `--val-samples` or `train.validation.samples`.
- **predict**: Run predict using `--model-package` (trained `.nnmodel` model) with one or more inputs in parallel (across threads on CPU, across GPUs on GPU). Output order matches input order.
- **test**: Evaluate a trained model (`--model-package`) on test samples and report loss, accuracy, and a confusion matrix (per-class TP/FP/FN/TN, precision/recall/F1, macro/micro/weighted averages). Results are printed to the console **and** written to `test_<samples>.json` in the `--output` directory (default: `<chosen samples manifest dir>/output`). The config comes from the package; samples come from `--samples`/IDX or the config's `test.samples` fallback. `--mode test` is still required because the package config was trained with `mode: "train"`.
- **calibrate**: Pick a free-energy out-of-distribution threshold. Requires `--id-images` and optionally `--ood-dir`. Options: `--id-images` (required, directory of ID images), `--ood-dir` (OOD root, auto-populated if empty), `--id-sample-count` (default 500), `--ood-sample-count` (default 1500), `--id-percentile` (default 95), `--no-fetch` (disable auto-download), `--output` (default: `<config_dir>/threshold.json`). Requires `--model-package` pointing to a trained `.nnmodel` package.

## Config Sample Paths and External Validation

The config can carry sample-manifest paths instead of passing them on the command line:

```json
{
  "mode": "train",
  "train": {
    "samples": "manifests/train.json",
    "validation": {
      "enabled": false,
      "samples": "manifests/val.json",
      "checkInterval": 2
    }
  },
  "test": {
    "samples": "manifests/test.json"
  }
}
```

| Config field | Description |
|--------------|-------------|
| `train.samples` | Training sample manifest. Used in train mode when no `--samples`, `--idx-data`, or `--idx-labels` option is given. |
| `train.validation.samples` | External validation manifest, nested under `train.validation`. Used in train mode when `--val-samples` is not given. |
| `test.samples` | Test sample manifest. Serialized into the `.nnmodel` package during training and used in test mode when no `--samples`, `--idx-data`, or `--idx-labels` option is given. |

### Path resolution

- Relative config paths (`train.samples`, `train.validation.samples`, `test.samples`) resolve against the directory containing the config file. For a `.nnmodel` package, embedded relative paths resolve against the package directory; absolute paths are used as-is.
- Relative CLI paths (`--samples`, `--val-samples`, `--idx-data`, `--idx-labels`) resolve against the current working directory.
- Resolved `test.samples` is serialized into `model.json` when the package is written, so it round-trips with the `.nnmodel` package.

### Precedence

- `--samples` and `--idx-data`/`--idx-labels` are CLI overrides and win over config sample paths in both train and test modes. Existing `--samples` vs `--idx-data` conflict rules are unchanged.
- `--val-samples` wins over `train.validation.samples`.
- `--val-samples` is valid only in train mode; using it outside train mode is an error.

### External validation semantics

Any external validation path — from `--val-samples` or `train.validation.samples` — implies external validation:

- The internal train/validation split is not performed and no training entries are removed. Training uses the full training manifest with the configured augmentation; validation samples are never augmented.
- Validation is enabled even if `train.validation.enabled` is `false`. `autoSize` and `size` are ignored; `checkInterval` still applies.
- Validation loss, best epoch, best model, `numValidationSamples` and TrainMonitor early stopping all use the external validation manifest.
- When no external validation path is present, the existing internal split behavior is unchanged.

### Test mode with a package

In test mode the model config comes from the `.nnmodel` package's `model.json`. If training used `test.samples`, the resolved path is serialized into the package and test mode uses it when `--samples` and IDX options are absent. `--samples` remains the runtime override. Because the package config was trained with `mode: "train"`, `--mode test` is still required. Test output defaults to `<chosen manifest dir>/output/test_<manifest>.json`.

### Minimal config-driven commands

```bash
# Train using mode, device, inputType and train.samples from the config
NN-CLI --model config.json --log-level info

# Train with an external validation override (CLI wins over train.validation.samples)
NN-CLI --model config.json --val-samples val_manifest.json --log-level info

# Test using test.samples embedded in the package (--mode test is still required)
NN-CLI --model-package trained_model.nnmodel --mode test --log-level info

# Test with a runtime sample override (--samples wins over test.samples)
NN-CLI --model-package trained_model.nnmodel --mode test --samples test_manifest.json --log-level info
```

## ANN Configuration

### ANN Config File (Train Mode)

```json
{
  "mode": "train",
  "device": "cpu",
  "numThreads": 0,
  "numGPUs": 0,
  "progressReports": 1000,
  "saveModelInterval": 10,
  "inputType": "vector",
  "outputType": "vector",
  "layers": [
    { "numNeurons": 784, "actvFunc": "relu" },
    { "numNeurons": 128, "actvFunc": "relu" },
    { "numNeurons": 64, "actvFunc": "relu" },
    { "numNeurons": 10, "actvFunc": "sigmoid" }
  ],
  "costFunction": {
    "type": "weightedSquaredDifference",
    "weights": [1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  },
  "train": {
    "numEpochs": 100,
    "batchSize": 64,
    "learningRate": 0.01,
    "dropoutRate": 0.3,
    "shuffleSeed": 0,
    "optimizer": { "type": "sgd" },
    "augmentationFactor": 2,
    "balanceAugmentation": true,
    "fullAugmentation": true,
    "autoClassWeights": true,
    "augmentationProbability": 0.5,
    "augmentationTransforms": {
      "horizontalFlip": true,
      "rotation": 15.0,
      "translation": 0.1,
      "brightness": 0.1,
      "contrast": 0.2,
      "gaussianNoise": 0.02
    }
  },
  "calibrate": {
    "idSampleCount": 500,
    "oodSampleCount": 1500,
    "idPercentile": 95,
    "fetchIfMissing": true
  },
  "test": {
    "batchSize": 64
  }
}
```

### ANN Config File (Predict/Test Mode)

```json
{
  "mode": "predict",
  "device": "gpu",
  "inputType": "vector",
  "outputType": "vector",
  "layers": [
    { "numNeurons": 784, "actvFunc": "relu" },
    { "numNeurons": 128, "actvFunc": "relu" },
    { "numNeurons": 64, "actvFunc": "relu" },
    { "numNeurons": 10, "actvFunc": "sigmoid" }
  ]
}
```

For predict/test/calibrate modes, use a `.nnmodel` package (see Model Package Format section below). Plain JSON configs without embedded parameters are used as architecture templates when loading from `.nnmodel`.

#### ANN Top-Level Fields

- `mode`: Operation mode (optional, default: `predict`) — *can be overridden by `--mode`*
- `device`: Execution device (optional, default: `cpu`) — *can be overridden by `--device`*
- `numThreads`: Number of CPU threads for CPU mode (optional, default: `0` = all available cores)
- `numGPUs`: Number of GPU devices for GPU mode (optional, default: `0` = all available GPUs)
- `progressReports`: Progress update frequency for all modes (optional, default: `1000`)
- `saveModelInterval`: Save a checkpoint every N epochs during training (optional, default: `10`; `0` = disabled)
- `inputType`: Input data type — `"vector"` (default) or `"image"` — *can be overridden by `--input-type`*
- `outputType`: Output data type — `"vector"` (default) or `"image"` — *can be overridden by `--output-type`*
- `inputShape`: Input image dimensions (`c`, `h`, `w`) — required when `inputType` is `"image"`
- `outputShape`: Output image dimensions (`c`, `h`, `w`) — required when `outputType` is `"image"`

#### ANN Cost Function Configuration (`costFunction`)

Optional object placed between `layers` and `train`. Controls the cost function used during training:

- `type`: `"squaredDifference"` (default), `"weightedSquaredDifference"`, or `"crossEntropy"`
- `weights`: Array of per-output-neuron weights (required when type is `"weightedSquaredDifference"`). Each weight multiplies the squared difference for the corresponding output neuron, allowing rare classes to receive higher penalty.

If omitted, the default `squaredDifference` loss is used (equivalent to standard MSE).

#### ANN Layers Configuration

- `numNeurons`: Number of neurons in the layer
- `actvFunc`: Activation function (`relu`, `sigmoid`, `tanh`, `softmax`)

#### ANN Training Configuration

- `samples`: Path to training sample manifest JSON (optional). Fallback when no `--samples`/IDX CLI option is given; see [Config Sample Paths and External Validation](#config-sample-paths-and-external-validation)
- `numEpochs`: Number of training epochs
- `batchSize`: Mini-batch size (default: 64)
- `learningRate`: Learning rate for gradient descent
- `shuffleSamples`: Shuffle sample order each epoch (default: `true`)
- `shuffleSeed`: RNG seed for per-epoch sample shuffling (default: `0` = non-deterministic). Set to a fixed value for reproducible training runs.
- `dropoutRate`: Dropout probability for hidden layers (default: `0.0` = disabled). Uses inverted dropout — activations are scaled by 1/(1−p) during training, no adjustment at inference
- `optimizer`: Object controlling the optimizer (default: SGD).
  - `type`: `"sgd"` (default) or `"adam"`
  - `beta1`: Adam beta1 (default: `0.9`)
  - `beta2`: Adam beta2 (default: `0.999`)
  - `epsilon`: Adam epsilon (default: `1e-8`)
- `learningRateScheduler`: Object controlling the learning-rate scheduler (default: none / disabled). Runs at each epoch boundary after validation and adjusts the learning rate for the next epoch
  - `type`: `"none"` (default, disabled), `"step"` (decay every `stepSize` epochs), `"cosine"` (cosine-anneal from `learningRate` to `minLearningRate` over the run), or `"plateau"` (reduce the LR after `patience` epochs without validation improvement)
  - `gamma`: Multiplicative decay factor (default: `0.1`; used by `step` and `plateau`)
  - `stepSize`: Step scheduler: epochs per decay step (default: `1`)
  - `minLearningRate`: Lower bound for the learning rate (default: `0.0`; used by `cosine` and `plateau`)
  - `patience`: Plateau scheduler: epochs without validation improvement before reducing the LR (default: `10`)
  - `minDelta`: Plateau scheduler: minimum validation-loss improvement to reset the patience counter (default: `0.0001`). Scheduler state is persisted across resume runs
- `augmentationFactor`: Multiply each class by N× using random transforms (default: `0` = disabled). NN-CLI applies transforms before passing samples to the library
- `balanceAugmentation`: Oversample minority classes up to the majority class count (default: `false`). When combined with `augmentationFactor`, the balanced count is also multiplied. Only the oversampled (extra) copies are augmented; the original samples are kept as-is
- `fullAugmentation`: Apply augmentation transforms to **all** training samples every epoch — not just the oversampled copies — for stronger regularisation (default: `false`). Independent of, and composable with, `balanceAugmentation`/`augmentationFactor` (validation samples are never augmented)
- `autoClassWeights`: Auto-compute inverse-frequency class weights and set `weightedSquaredDifference` cost function (default: `false`). Only applies when no manual `costFunction.weights` are specified
- `augmentationProbability`: Probability of applying each enabled transform per augmented sample (default: `0.5` = 50% chance)
- `augmentationTransforms`: Object controlling individual augmentation transforms. Numeric values control intensity; set to `0` to disable. `horizontalFlip` is a boolean (no intensity parameter). Defaults shown below:

  | Transform | Type | Default | Meaning | Disabled |
  |---|---|---|---|---|
  | `horizontalFlip` | `bool` | `true` | Mirror along vertical axis | `false` |
  | `rotation` | `float` | `15.0` | ±15° max rotation | `0` |
  | `translation` | `float` | `0.1` | ±10% max shift | `0` |
  | `brightness` | `float` | `0.1` | ±0.1 max delta | `0` |
  | `contrast` | `float` | `0.2` | range 0.8–1.2× (delta from 1.0) | `0` |
  | `gaussianNoise` | `float` | `0.02` | σ=0.02 noise stddev | `0` |
  | `randomErasing` | `float` | `0.0` | Max area fraction to erase (cutout) | `0` |
  | `hueShift` | `float` | `0.0` | Max hue shift (fraction of 360°) | `0` |
  | `scaling` | `float` | `0.0` | Max zoom deviation from 1.0× | `0` |
  | `elasticDeformation` | `object` | — | Elastic deformation config | `alpha: 0` |
  | `elasticDeformation.alpha` | `float` | `0.0` | Deformation intensity | `0` |
  | `elasticDeformation.sigma` | `float` | `5.0` | Deformation smoothness | — |

- `validation`: Object controlling validation for overfitting detection. By default a held-out portion of training samples is evaluated after each epoch (or every N epochs), and the validation loss is reported alongside training loss; that internal split is stratified (preserves class distribution) and deterministic. If `samples` (or `--val-samples`) is set, the external validation manifest is used instead and the internal split is disabled.

  | Field | Type | Default | Description |
  |---|---|---|---|
  | `enabled` | `bool` | `true` | Enable validation split |
  | `autoSize` | `bool` | `true` | Auto-select split ratio based on dataset size |
  | `size` | `float` | `0.15` | Fixed validation fraction (0.0–1.0). Only used when `autoSize` is `false` |
  | `checkInterval` | `int` | `1` | Run validation every N epochs (1 = every epoch) |
  | `samples` | `string` | — | Path to an external validation manifest. When set, external validation is enabled, the internal split is disabled, `enabled` is overridden to `true`, and `autoSize`/`size` are ignored; `checkInterval` still applies. `--val-samples` overrides this path. |

  Auto-size ratios: <1k samples → 20%, 1k–10k → 15%, 10k–100k → 10%, 100k–1M → 2%, >1M → 1%.
  To disable validation: `"validation": { "enabled": false }`

- `monitoring`: Object controlling training health monitoring and early stopping. Tracks loss trends and stops training when no progress is being made. When validation is enabled, the monitor uses validation loss; otherwise it uses training loss. Saves the best model to `output/best_model.json` (overwritten on each new best).

  | Field | Type | Default | Description |
  |---|---|---|---|
  | `enabled` | `bool` | `false` | Enable training monitoring |
  | `checkInterval` | `int` | `5` | Evaluate health metrics every N epochs |
  | `patience` | `int` | `20` | Stop after this many consecutive check intervals without improvement |
  | `metrics.lossStagnation.enabled` | `bool` | `true` | Track whether loss is improving |
  | `metrics.lossStagnation.minDelta` | `float` | `0.0001` | Minimum loss decrease to count as improvement |
  | `metrics.lossExplosion.enabled` | `bool` | `true` | Detect loss blowing up (NaN or sudden spike) |
  | `metrics.lossExplosion.threshold` | `float` | `10.0` | Stop if loss exceeds this × best loss |

  Example — enable monitoring with custom patience:
  ```json
  "monitoring": {
      "enabled": true,
      "patience": 30
  }
  ```

  Example — only rotation (strong) and translation, nothing else:

  ```json
  "augmentationTransforms": {
    "horizontalFlip": false,
    "rotation": 30.0,
    "translation": 0.15,
    "brightness": 0,
    "contrast": 0,
    "gaussianNoise": 0
  }
  ```

#### ANN Test Configuration

- `samples`: Path to test sample manifest JSON (optional). Used in test mode when no `--samples`/IDX CLI option is given; resolved relative to the config/package directory and serialized into the `.nnmodel` package during training. `--samples` overrides it at runtime. See [Config Sample Paths and External Validation](#config-sample-paths-and-external-validation).
- `fetchSize`: Fetch/streaming window for test/predict (default: `64`). Samples loaded into memory per provider call during `--mode test`. Unlike train's `batchSize`, there is no optimizer update boundary here — it is purely a host-RAM window fanned out across workers

## CNN Configuration

### CNN Config File (Train Mode)

```json
{
  "mode": "train",
  "device": "cpu",
  "numThreads": 0,
  "numGPUs": 0,
  "progressReports": 1000,
  "saveModelInterval": 10,
  "inputType": "vector",
  "outputType": "vector",
  "inputShape": { "c": 1, "h": 28, "w": 28 },
  "convolutionalLayers": [
    { "type": "conv", "numFilters": 8, "filterH": 3, "filterW": 3, "strideY": 1, "strideX": 1, "slidingStrategy": "valid" },
    { "type": "relu" },
    { "type": "pool", "poolType": "max", "poolH": 2, "poolW": 2, "strideY": 2, "strideX": 2 },
    { "type": "flatten" }
  ],
  "denseLayers": [
    { "numNeurons": 128, "actvFunc": "relu" },
    { "numNeurons": 10, "actvFunc": "sigmoid" }
  ],
  "costFunction": {
    "type": "weightedSquaredDifference",
    "weights": [1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
  },
  "train": {
    "numEpochs": 10,
    "batchSize": 64,
    "learningRate": 0.01,
    "dropoutRate": 0.3,
    "shuffleSeed": 0,
    "optimizer": { "type": "sgd" },
    "augmentationFactor": 2,
    "balanceAugmentation": true,
    "fullAugmentation": true,
    "autoClassWeights": true,
    "augmentationProbability": 0.5,
    "augmentationTransforms": {
      "horizontalFlip": true,
      "rotation": 15.0
    }
  },
  "calibrate": {
    "idSampleCount": 500,
    "oodSampleCount": 1500,
    "idPercentile": 95,
    "fetchIfMissing": true
  },
  "test": {
    "batchSize": 64
  }
}
```

#### CNN Top-Level Fields

- `mode`: Operation mode (optional, default: `predict`) — *can be overridden by `--mode`*
- `device`: Execution device (optional, default: `cpu`) — *can be overridden by `--device`*
- `numThreads`: Number of CPU threads for CPU mode (optional, default: `0` = all available cores)
- `numGPUs`: Number of GPU devices for GPU mode (optional, default: `0` = all available GPUs)
- `progressReports`: Progress update frequency for all modes (optional, default: `1000`)
- `saveModelInterval`: Save a checkpoint every N epochs during training (optional, default: `10`; `0` = disabled)
- `inputType`: Input data type — `"vector"` (default) or `"image"` — *can be overridden by `--input-type`*
- `outputType`: Output data type — `"vector"` (default) or `"image"` — *can be overridden by `--output-type`*
- `inputShape`: Input tensor dimensions (`c` channels, `h` height, `w` width)
- `outputShape`: Output image dimensions (`c`, `h`, `w`) — required when `outputType` is `"image"`

#### CNN Cost Function Configuration (`costFunction`)

Same as ANN — optional object placed between `denseLayers` and `train`:

- `type`: `"squaredDifference"` (default), `"weightedSquaredDifference"`, or `"crossEntropy"`
- `weights`: Array of per-output-neuron weights (required when type is `"weightedSquaredDifference"`)

#### CNN Layers Configuration (`convolutionalLayers`)

Each layer has a `type` field:

- **conv**: Convolutional layer
  - `numFilters`, `filterH`, `filterW`, `strideY`, `strideX`, `slidingStrategy` (`valid` or `same`)
- **relu**: ReLU activation layer
- **pool**: Pooling layer
  - `poolType` (`max` or `avg`), `poolH`, `poolW`, `strideY`, `strideX`
- **flatten**: Flatten 3D feature maps to 1D vector
- **globalavgpool**: Global average pooling layer (no additional fields)
- **globaldualpool**: Global dual pooling (max + avg) layer (no additional fields)
- **instancenorm**: Instance normalization layer
  - `epsilon`: Epsilon for numerical stability (default: `1e-5`)
  - `momentum`: Momentum for running statistics (default: `0.1`)
- **batchnorm**: Batch normalization layer (same fields as instancenorm)
- **residual_start**: Start of a residual block (no additional fields)
- **residual_end**: End of a residual block (no additional fields)

#### Dense Layers Configuration (`denseLayers`)

- `numNeurons`: Number of neurons in the layer
- `actvFunc`: Activation function (`relu`, `sigmoid`, `tanh`, `softmax`)

#### CNN Training Configuration

- `samples`: Path to training sample manifest JSON (optional). Fallback when no `--samples`/IDX CLI option is given; see [Config Sample Paths and External Validation](#config-sample-paths-and-external-validation)
- `numEpochs`: Number of training epochs
- `batchSize`: Mini-batch size (default: 64)
- `learningRate`: Learning rate for gradient descent
- `shuffleSamples`: Shuffle sample order each epoch (default: `true`)
- `shuffleSeed`: RNG seed for per-epoch sample shuffling (default: `0` = non-deterministic). Set to a fixed value for reproducible training runs.
- `dropoutRate`: Dropout probability for dense hidden layers (default: `0.0` = disabled). Convolutional layers are not affected
- `optimizer`: Object controlling the optimizer (default: SGD).
  - `type`: `"sgd"` (default) or `"adam"`
  - `beta1`: Adam beta1 (default: `0.9`)
  - `beta2`: Adam beta2 (default: `0.999`)
  - `epsilon`: Adam epsilon (default: `1e-8`)
- `learningRateScheduler`: Learning-rate scheduler (same fields as ANN — see above for details)
- `augmentationFactor`: Multiply each class by N× using random image transforms (default: `0` = disabled)
- `balanceAugmentation`: Oversample minority classes up to the majority class count (default: `false`). Only the oversampled copies are augmented; originals are kept as-is
- `fullAugmentation`: Apply augmentation to all training samples every epoch (not just the oversampled copies), for stronger regularisation (default: `false`). Composable with `balanceAugmentation`/`augmentationFactor`
- `autoClassWeights`: Auto-compute inverse-frequency class weights (default: `false`)
- `augmentationProbability`: Probability of applying each enabled transform (default: `0.5`)
- `augmentationTransforms`: Control individual transforms (same fields as ANN — see above for defaults)
- `validation`: Train/validation split for overfitting detection (same fields as ANN — see above for details)
- `monitoring`: Training health monitoring and early stopping (same fields as ANN — see above for details)

#### CNN Test Configuration

- `samples`: Path to test sample manifest JSON (optional). Used in test mode when no `--samples`/IDX CLI option is given; resolved relative to the config/package directory and serialized into the `.nnmodel` package during training. `--samples` overrides it at runtime. See [Config Sample Paths and External Validation](#config-sample-paths-and-external-validation).
- `fetchSize`: Fetch/streaming window for test/predict (default: `64`). Samples loaded into memory per provider call during `--mode test`. Unlike train's `batchSize`, there is no optimizer update boundary here — it is purely a host-RAM window fanned out across workers

## Model Output (output from training)

Training produces a `.nnmodel` package (tar archive containing `model.json` + `params.bin`). This package is generated by `--mode train` and is the required format for `--mode predict` and `--mode test` (plain JSON configs are rejected for non-train modes). The package can be created from a trained model using:

```bash
tar -cf model.nnmodel model.json params.bin
```

The saved model JSON also includes `trainMetadata` with training history:

- `startTime`, `endTime`, `durationSeconds`, `durationFormatted`: Training timing
- `numSamples`: Total training samples processed
- `finalLoss`: Final training loss
- `lastEpoch`: 0-based index of last completed epoch
- `stopReason`: Reason training stopped (empty if completed normally)
- `bestEpoch`, `bestLoss`: Epoch and loss of the best model
- `epochs`: Array of per-epoch records with `epoch`, `loss`, `learningRate`, `valLoss` (if validation enabled), `hasValLoss`, `isBest`, `completionTime`
- `numValidationSamples`, `finalValidationLoss`, `bestValidationLoss`, `bestValidationEpoch`: Validation metrics (if validation enabled)

## Model Package Format (.nnmodel)

NN-CLI uses `.nnmodel` packages (tar archives containing `model.json` + `params.bin`) for non-train modes. Plain JSON configs are rejected for predict/test/calibrate — only `.nnmodel` or `.nnmodel.tar` files are accepted.

The `NN-CLI_ModelPackage::isPackage()` function checks for `.nnmodel` or `.nnmodel.tar` extensions.

To create a `.nnmodel` package from a trained model:

```bash
tar -cf model.nnmodel model.json params.bin
```

To extract:

```bash
tar -xf model.nnmodel
```

## Samples File (JSON format)

Training samples with input/output pairs. Values can be numeric vectors or image file paths (when `inputType`/`outputType` is `"image"`):

**Vector format** (default):

```json
{
  "samples": [
    {
      "input": [0.0, 0.5, 1.0, 0.75],
      "output": [1.0, 0.0]
    },
    {
      "input": [1.0, 0.25, 0.0, 0.5],
      "output": [0.0, 1.0]
    }
  ]
}
```

**Image format** (when `inputType` and/or `outputType` is `"image"`):

```json
{
  "samples": [
    {
      "input": "images/cat_01.png",
      "output": [1.0, 0.0]
    },
    {
      "input": "images/dog_01.png",
      "output": [0.0, 1.0]
    }
  ]
}
```

Image paths can be absolute or relative to the samples file location. Images are automatically loaded, resized to match `inputShape` (or `outputShape`), normalised to [0, 1], and converted to NCHW layout.

## Input File (for predict mode)

The input file uses an `"inputs"` array to support batch predictions (one or more inputs in a single run).

**Vector format** (default):

```json
{
  "inputs": [
    [0.0, 0.5, 1.0, 0.75],
    [1.0, 0.25, 0.0, 0.5]
  ]
}
```

**Image format** (when `inputType` is `"image"`):

```json
{
  "inputs": ["photo1.png", "photo2.png"]
}
```

## Predict Output

When `outputType` is `"vector"` (default), the output is a JSON file with an `"outputs"` array (one entry per input) and batch metadata:

```json
{
  "predictMetadata": {
    "startTime": "2026-02-22T10:30:00-03:00",
    "endTime": "2026-02-22T10:30:01-03:00",
    "durationSeconds": 0.123,
    "durationFormatted": "0s",
    "numInputs": 2
  },
  "outputs": [
    [0.95, 0.05],
    [0.10, 0.90]
  ]
}
```

When `outputType` is `"image"`, the prediction outputs are saved as numbered PNG images (0.png, 1.png, ...) inside a folder instead of a JSON file.

## IDX File Format

As an alternative to JSON samples, you can use IDX format files (commonly used for MNIST and similar datasets):

- **IDX3**: Multi-dimensional data (e.g., images)
- **IDX1**: Labels

The data is automatically normalized to 0-1 range and labels are one-hot encoded. For CNN configs, the IDX image data is automatically reshaped to match the `inputShape` specified in the config.

## Examples

### Training from config sample paths

```bash
NN-CLI --model config.json --log-level info
```

### Training with external validation override

```bash
NN-CLI --model config.json --val-samples val_samples.json --log-level info
```

### Training with CLI --samples override

```bash
NN-CLI --model ann_config.json --samples train_samples.json
```

### ANN: Training with IDX files (MNIST)

```bash
NN-CLI --model examples/MNIST/mnist_ann_config.json --idx-data train-images-idx3-ubyte --idx-labels train-labels-idx1-ubyte
```

### CNN: Training with IDX files (MNIST)

```bash
NN-CLI --model examples/MNIST/mnist_cnn_config.json --idx-data train-images-idx3-ubyte --idx-labels train-labels-idx1-ubyte
```

### Training on GPU

```bash
NN-CLI --model config.json --device gpu --samples train_samples.json
```

### Calibrating OOD threshold

```bash
NN-CLI --model-package trained_model.nnmodel --mode calibrate --device cpu --id-images /path/to/id/images --output threshold.json
```

### Running predict

```bash
NN-CLI --model-package trained_model.nnmodel --mode predict --input test_input.json
```

### Testing with config test.samples (package)

```bash
NN-CLI --model-package trained_model.nnmodel --mode test
```

### Testing with CLI --samples override

```bash
NN-CLI --model-package trained_model.nnmodel --mode test --samples test_data.json
```

Metrics (loss, accuracy, confusion matrix) are printed and saved to `test_<manifest>.json` under the chosen manifest's directory/output (override the directory with `--output`).

### Testing with IDX files

```bash
NN-CLI --model-package trained_model.nnmodel --mode test --idx-data t10k-images-idx3-ubyte --idx-labels t10k-labels-idx1-ubyte
```

### Training with image files

```bash
NN-CLI --model config.json --input-type image --samples image_samples.json
```

### Predicting with image input and output

```bash
NN-CLI --model-package trained_model.nnmodel --mode predict --input-type image --output-type image --input input.json
```

## Image Support

NN-CLI supports image file paths in samples and input JSON files. Images are automatically loaded, resized, normalised to [0, 1], and converted to NCHW layout. Supported read formats: JPEG, PNG, BMP, GIF, TGA, PSD, HDR, PIC. Supported write formats: PNG, JPEG, BMP.

Set `"inputType": "image"` and/or `"outputType": "image"` in the config JSON or use the `--input-type` / `--output-type` CLI options. When using image input for ANN, an `inputShape` with `c`, `h`, `w` must be provided. When using image output, an `outputShape` must be provided.

Image loading uses the [stb](https://github.com/nothings/stb) header-only library (bundled in `libs/stb/`).

## License

See [LICENSE.md](LICENSE.md) for details.
