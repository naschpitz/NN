# NN-CLI — Neural Network CLI Tool

JSON-config-driven CLI for training, predicting, testing, and calibrating neural networks. Supports both ANN and CNN models with CPU/GPU execution.

## Build & tests

From the repo root, `./build.sh --only NN-CLI`; see the root
[AGENTS.md](../AGENTS.md#build) for profiles, Qt6 kit and the test binary table.

## Dependencies

- Qt6 Core + Concurrent
- CNN (PUBLIC — transitively provides ANN + OpenCLWrapper)
- ncurses-wide (training terminal UI)
- tcmalloc (optional, lower RSS under heavy augmentation)
- nlohmann/json (header-only, in `libs/nlohmann/`)
- stb (header-only, in `libs/stb/`)

## Architecture

MVC pattern: `App` → `Controller` → `{Model (Runner), View (Window)}`

| Layer | Class | Role |
|-------|-------|------|
| App | `NN-CLI_App` | Entry point, config loading, mode dispatch |
| Controller | `TrainController`, `PredictController`, `TestController`, `CalibrateController` | Orchestrate training/prediction/test/calibration flow |
| Model | `Runner<CoreT, CoreConfigT>` (`ANNRunner` / `CNNRunner`) | Bridge to ANN::Core / CNN::Core |
| View | `NN-CLI_TerminalUI_*` (Panel, Table, Window, ProgressBar) | ncurses terminal UI |
| Signals | `RunnerBase` (QObject) | Runner signals connected directly by the controllers |

## Config format

JSON config controls: device, layers, training params, I/O, augmentation, validation split, and
optional sample-manifest paths (`train.samples`, `train.validation.samples`, `test.samples`);
`--val-samples` overrides validation externally. See `examples/MNIST/` for valid configs.

## Gotchas

- `nncli_common` OBJECT library compiles shared sources once (linked into both NN-CLI and test_nncli)
- tcmalloc linked with `--no-as-needed` to prevent modern linkers from stripping it
- Terminal UI uses ncurses-wide (check for `ncursesw` library)
