#include "NN-CLI_CNNRunner.hpp"
#include "NN-CLI_TuiState.hpp"

#include "NN-CLI_CalibrateUtils.hpp"
#include "NN-CLI_CNNLoader.hpp"
#include "NN-CLI_DataLoader.hpp"
#include "NN-CLI_GpuAugmenter.hpp"
#include "Common/Common_TrainMonitor.hpp"
#include <OCLW_Core.hpp>
#include "NN-CLI_DataSplitter.hpp"
#include "NN-CLI_ImageLoader.hpp"
#include "NN-CLI_PredictSummary.hpp"
#include "NN-CLI_RunnerUtils.hpp"
#include "NN-CLI_TestSummary.hpp"
#include "NN-CLI_TrainSummary.hpp"
#include "NN-CLI_Utils.hpp"

#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <json.hpp>

#include "Common/Common_Utils.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <QMutex>
#include <numeric>

namespace fs = std::filesystem;

using namespace NN_CLI;

//===================================================================================================================//

CNNRunner::CNNRunner(const QCommandLineParser& parser, LogLevel logLevel, IOConfig& ioConfig,
                     AugmentationConfig& augConfig, std::unique_ptr<CNN::Core<float>>& core,
                     CNN::CoreConfig<float>& coreConfig, const QString& configPath)
  : Runner(parser, logLevel, ioConfig, augConfig, core, coreConfig, configPath)
{
}

//===================================================================================================================//
//  Accessors
//===================================================================================================================//

std::vector<std::string> CNNRunner::getTimingLines(int maxWidth) const
{
  return this->profiler.getTimingLines(maxWidth);
}

//===================================================================================================================//

ulong CNNRunner::getNumOutputClasses() const
{
  if (!this->coreConfig.layersConfig.denseLayers.empty())
    return this->coreConfig.layersConfig.denseLayers.back().numNeurons;
  return 0;
}

//===================================================================================================================//
//  Model info overrides
//===================================================================================================================//

ulong CNNRunner::getTotalParameters() const
{
  return TrainSummary::countCNNParameters(this->coreConfig);
}

//===================================================================================================================//

std::string CNNRunner::getNetworkType() const
{
  return "CNN";
}

//===================================================================================================================//

std::string CNNRunner::getInputShapeString() const
{
  const auto& s = this->coreConfig.inputShape;
  return std::to_string(s.c) + " x " + std::to_string(s.h) + " x " + std::to_string(s.w);
}

//===================================================================================================================//

ulong CNNRunner::getNumConvLayers() const
{
  ulong count = 0;

  for (const auto& l : this->coreConfig.layersConfig.cnnLayers) {
    if (l.type == CNN::LayerType::CONV)
      count++;
  }

  return count;
}

//===================================================================================================================//

ulong CNNRunner::getNumDenseLayers() const
{
  return this->coreConfig.layersConfig.denseLayers.size();
}

//===================================================================================================================//

ulong CNNRunner::getNumResidualBlocks() const
{
  ulong count = 0;

  for (const auto& l : this->coreConfig.layersConfig.cnnLayers) {
    if (l.type == CNN::LayerType::RESIDUAL_START)
      count++;
  }

  return count;
}

//===================================================================================================================//
//  Mode methods
//===================================================================================================================//

int CNNRunner::train()
{
  if (NN_CLI::Utils<float>::checkSamplesIdxDataConflict(this->parser))
    return 1;

  QString inputFilePath;
  DataLoader<CNN::Sample<float>> dataLoader;
  const CNN::Shape3D& inputShape = this->coreConfig.inputShape;
  int inputC = static_cast<int>(inputShape.c);
  int inputH = static_cast<int>(inputShape.h);
  int inputW = static_cast<int>(inputShape.w);

  const std::string configSamplePath =
    NN_CLI::RunnerUtils::resolveConfigSampleFallback(this->parser, this->coreConfig.trainConfig.samples);

  if (this->parser.isSet("samples")) {
    inputFilePath = this->parser.value("samples");
    dataLoader.loadManifest(inputFilePath.toStdString(), this->ioConfig, inputC, inputH, inputW,
                            static_cast<int>(this->ioConfig.outputC), static_cast<int>(this->ioConfig.outputH),
                            static_cast<int>(this->ioConfig.outputW));
  } else if (!configSamplePath.empty()) {
    inputFilePath = QString::fromStdString(configSamplePath);
    dataLoader.loadManifest(inputFilePath.toStdString(), this->ioConfig, inputC, inputH, inputW,
                            static_cast<int>(this->ioConfig.outputC), static_cast<int>(this->ioConfig.outputH),
                            static_cast<int>(this->ioConfig.outputW));
  } else {
    auto [samples, success] = this->loadSamplesFromOptions("train", inputFilePath);

    if (!success)
      return 1;

    dataLoader.loadFromMemory(std::move(samples), inputC, inputH, inputW);
  }

  ulong totalOriginalSamples = dataLoader.numSamples();

  const auto& validationConfig = this->augConfig.validationConfig;
  const std::string externalValidationPath =
    NN_CLI::RunnerUtils::resolveExternalValidationPath(this->parser, this->augConfig);
  const bool externalValidation = !externalValidationPath.empty();
  const bool internalValidation = validationConfig.enabled && !externalValidation;
  const bool validationEnabled = internalValidation || externalValidation;

  DataSplit split;
  float validationRatio = 0.0f;
  bool validationAuto = false;
  DataLoader<CNN::Sample<float>> validationDataLoader;
  std::vector<ulong> externalValidationIndices;

  if (externalValidation) {
    try {
      validationDataLoader.loadManifest(
        externalValidationPath, this->ioConfig, inputC, inputH, inputW, static_cast<int>(this->ioConfig.outputC),
        static_cast<int>(this->ioConfig.outputH), static_cast<int>(this->ioConfig.outputW));
    } catch (const std::exception& e) {
      std::cerr << "Error: Failed to load external validation samples '" << externalValidationPath << "': " << e.what()
                << "\n";
      return 1;
    }

    if (validationDataLoader.numSamples() == 0) {
      std::cerr << "Error: External validation manifest is empty: " << externalValidationPath << "\n";
      return 1;
    }

    externalValidationIndices.resize(validationDataLoader.numSamples());
    std::iota(externalValidationIndices.begin(), externalValidationIndices.end(), 0UL);

    this->validationState.enabled = true;
    this->validationState.checkInterval = validationConfig.checkInterval;
    this->validationState.numValSamples = validationDataLoader.numSamples();

    // External validation: train on the full training manifest (augmentation rules apply to training only).
    dataLoader.planAugmentation(this->augConfig.augmentationFactor, this->augConfig.balanceAugmentation,
                                this->augConfig.fullAugmentation);
  } else if (validationConfig.enabled) {
    validationRatio =
      validationConfig.autoSize ? DataSplitter::computeAutoValSize(dataLoader.numSamples()) : validationConfig.size;
    validationAuto = validationConfig.autoSize;
    auto allOutputs = dataLoader.getAllOutputs();
    split = DataSplitter::stratifiedSplit(allOutputs, validationRatio);
    this->validationState.enabled = true;
    this->validationState.checkInterval = validationConfig.checkInterval;
    this->validationState.numValSamples = split.validationIndices.size();

    split.trainIndices =
      dataLoader.planAugmentation(this->augConfig.augmentationFactor, this->augConfig.balanceAugmentation,
                                  this->augConfig.fullAugmentation, split.trainIndices);
  } else {
    this->validationState.enabled = false;
    dataLoader.planAugmentation(this->augConfig.augmentationFactor, this->augConfig.balanceAugmentation,
                                this->augConfig.fullAugmentation);
  }

  if (this->augConfig.autoClassWeights && this->coreConfig.costFunctionConfig.weights.empty()) {
    auto allOutputs = dataLoader.getAllOutputs();
    std::vector<std::vector<float>> trainingOutputs;

    if (internalValidation) {
      trainingOutputs.reserve(split.trainIndices.size());

      for (ulong idx : split.trainIndices)
        trainingOutputs.push_back(allOutputs[idx]);
    } else {
      trainingOutputs = std::move(allOutputs);
    }

    std::vector<float> weights = NN_CLI::Utils<float>::computeClassWeightsFromOutputs(trainingOutputs);

    if (this->coreConfig.costFunctionConfig.type == Common::CostFunctionType::SQUARED_DIFFERENCE)
      this->coreConfig.costFunctionConfig.type = Common::CostFunctionType::WEIGHTED_SQUARED_DIFFERENCE;

    this->coreConfig.costFunctionConfig.weights = weights;
    this->core = CNN::Core<float>::makeCore(this->coreConfig);
  }

  ulong numValidationSamples = externalValidation ? validationDataLoader.numSamples()
                                                  : (validationConfig.enabled ? split.validationIndices.size() : 0);
  ulong numOriginalTrainSamples =
    internalValidation ? totalOriginalSamples - split.validationIndices.size() : totalOriginalSamples;
  ulong numTrainSamples = internalValidation ? split.trainIndices.size() : dataLoader.numSamples();

  this->_numOriginalTrainSamples = numOriginalTrainSamples;
  this->_numTrainSamples = numTrainSamples;
  this->_numValidationSamples = numValidationSamples;

  emit this->modelInfoUpdated("totalOriginalSamples", std::to_string(totalOriginalSamples));
  emit this->modelInfoUpdated("numTrainSamples", std::to_string(numTrainSamples));
  emit this->modelInfoUpdated("numValidationSamples", std::to_string(numValidationSamples));

  // When validation is enabled, NN-CLI handles monitoring with validation loss.
  std::shared_ptr<Common::TrainMonitor<float>> trainMonitor;

  if (validationEnabled && this->coreConfig.trainConfig.monitoringConfig.enabled) {
    trainMonitor = std::make_shared<Common::TrainMonitor<float>>(this->coreConfig.trainConfig.monitoringConfig);
    this->coreConfig.trainConfig.monitoringConfig.enabled = false;
    this->core = CNN::Core<float>::makeCore(this->coreConfig);
  }

  std::shared_ptr<CNN::Core<float>> validationCore;

  if (validationEnabled) {
    CNN::CoreConfig<float> validationCoreConfig = this->coreConfig;
    validationCoreConfig.modeType = Common::ModeType::TEST;

    std::vector<std::vector<float>> validationOutputs;

    if (externalValidation) {
      validationOutputs = validationDataLoader.getAllOutputs();
    } else {
      auto allOutputs = dataLoader.getAllOutputs();
      validationOutputs.reserve(split.validationIndices.size());

      for (ulong idx : split.validationIndices)
        validationOutputs.push_back(allOutputs[idx]);
    }

    std::vector<float> validationWeights = NN_CLI::Utils<float>::computeClassWeightsFromOutputs(validationOutputs);
    validationCoreConfig.costFunctionConfig.weights = validationWeights;

    validationCore = CNN::Core<float>::makeCore(validationCoreConfig);
  }

  std::unique_ptr<GpuAugmenterPool> gpuAugPool;

  if (this->coreConfig.deviceType == Common::DeviceType::GPU && this->ioConfig.inputType == DataType::IMAGE) {
    OpenCLWrapper::Core::initialize(false);
    int totalGpus = static_cast<int>(OpenCLWrapper::Core::getNumDevices());
    int numAugGpus = (this->coreConfig.numGPUs > 0) ? std::min(totalGpus, this->coreConfig.numGPUs) : totalGpus;

    if (numAugGpus > 0) {
      std::vector<int> deviceIndices;

      for (int i = 0; i < numAugGpus; i++)
        deviceIndices.push_back(i);

      gpuAugPool =
        std::make_unique<GpuAugmenterPool>(deviceIndices, static_cast<ulong>(inputC), static_cast<ulong>(inputH),
                                           static_cast<ulong>(inputW), this->logLevel);
      dataLoader.setGpuAugmenterPool(gpuAugPool.get());
    }
  }

  const DataLoader<CNN::Sample<float>>* validationDataLoaderPtr = nullptr;
  const std::vector<ulong>* validationIndicesPtr = nullptr;

  if (externalValidation) {
    validationDataLoaderPtr = &validationDataLoader;
    validationIndicesPtr = &externalValidationIndices;
  } else if (validationConfig.enabled) {
    validationDataLoaderPtr = &dataLoader;
    validationIndicesPtr = &split.validationIndices;
  }

  this->setupTrainCallback(inputFilePath, validationCore, trainMonitor, validationDataLoaderPtr, validationIndicesPtr);

  if (gpuAugPool) {
    QObject::connect(
      &gpuAugPool->getGpuAugmenterPoolSignals(), &GpuAugmenterPoolSignals::timingUpdate, this,
      [this](bool active) {
        this->profiler.onEvent(CNN::TimingPhase::Augmentation, active ? CNN::TimingEvent::Begin : CNN::TimingEvent::End,
                               -1);
      },

      Qt::DirectConnection);
  }

  // Prepend loaded epoch history into the core before training starts, so
  // checkpoints during training serialize the full history, not just new epochs.
  if (!this->coreConfig.loadedTrainMetadata.epochHistory.empty()) {
    this->core->prependEpochHistory(this->coreConfig.loadedTrainMetadata.epochHistory);
    this->coreConfig.loadedTrainMetadata.epochHistory.clear();
  }

  // Drive the "Samples" data-loading progress bar: the DataLoader emits this
  // signal (from its worker threads) as each batch is loaded/augmented.
  QObject::connect(
    &dataLoader.getDataLoaderSignals(), &DataLoaderSignals::loadingProgress, this,
    [this](ulong current, ulong total, ulong batchIndex, ulong totalBatches, SampleLoadType loadType) {
      emit this->sampleLoadProgress(current, total, batchIndex, totalBatches, loadType == SampleLoadType::Validation);
    },

    Qt::DirectConnection);

  if (internalValidation) {
    auto trainProvider = dataLoader.makeSampleProvider(
      this->augConfig.transforms, this->augConfig.augmentationProbability, SampleLoadType::Train, split.trainIndices);
    this->core->train(split.trainIndices.size(), trainProvider);
  } else {
    auto sampleProvider = dataLoader.makeSampleProvider(this->augConfig.transforms,
                                                        this->augConfig.augmentationProbability, SampleLoadType::Train);
    this->core->train(dataLoader.numSamples(), sampleProvider);
  }

  return this->finishTrain(inputFilePath);
}

//===================================================================================================================//

int CNNRunner::test()
{
  if (NN_CLI::Utils<float>::checkSamplesIdxDataConflict(this->parser))
    return 1;

  QString inputFilePath;
  DataLoader<CNN::Sample<float>> dataLoader;
  const CNN::Shape3D& inputShape = this->coreConfig.inputShape;
  int inputC = static_cast<int>(inputShape.c);
  int inputH = static_cast<int>(inputShape.h);
  int inputW = static_cast<int>(inputShape.w);

  const std::string configSamplePath =
    NN_CLI::RunnerUtils::resolveConfigSampleFallback(this->parser, this->coreConfig.testConfig.samples);

  if (this->parser.isSet("samples")) {
    inputFilePath = this->parser.value("samples");
    dataLoader.loadManifest(inputFilePath.toStdString(), this->ioConfig, inputC, inputH, inputW,
                            static_cast<int>(this->ioConfig.outputC), static_cast<int>(this->ioConfig.outputH),
                            static_cast<int>(this->ioConfig.outputW));
  } else if (!configSamplePath.empty()) {
    inputFilePath = QString::fromStdString(configSamplePath);
    dataLoader.loadManifest(inputFilePath.toStdString(), this->ioConfig, inputC, inputH, inputW,
                            static_cast<int>(this->ioConfig.outputC), static_cast<int>(this->ioConfig.outputH),
                            static_cast<int>(this->ioConfig.outputW));
  } else {
    auto [samples, success] = this->loadSamplesFromOptions("test", inputFilePath);

    if (!success)
      return 1;
    dataLoader.loadFromMemory(std::move(samples), inputC, inputH, inputW);
  }

  if (this->logLevel > LogLevel::QUIET && !isTuiActive())
    TestSummary::printCNN(this->coreConfig, dataLoader.numSamples());

  // Class-weighted test core, symmetric to validation: real images stay at natural prevalence,
  // the loss is weighted so a minority class is not drowned out of a single scalar. Mirrors the
  // validation setup (the confusion matrix is argmax-based and unaffected — only the loss moves).
  std::vector<std::vector<float>> testOutputs = dataLoader.getAllOutputs();
  std::vector<float> testWeights = NN_CLI::Utils<float>::computeClassWeightsFromOutputs(testOutputs);

  CNN::CoreConfig<float> testCoreConfig = this->coreConfig;
  testCoreConfig.modeType = Common::ModeType::TEST;
  testCoreConfig.costFunctionConfig.weights = testWeights;

  std::shared_ptr<CNN::Core<float>> testCore = CNN::Core<float>::makeCore(testCoreConfig);
  testCore->setParameters(this->core->getParameters());
  testCore->syncParametersToGPU();

  this->emitProgressFromCore(*testCore);

  auto sampleProvider = dataLoader.makeSampleProvider({}, 0.0f);

  auto testStart = std::chrono::system_clock::now();
  std::string startTimeStr = Common::Utils::formatISO8601();

  Common::TestResult<float> result = testCore->test(dataLoader.numSamples(), sampleProvider);

  auto testEnd = std::chrono::system_clock::now();
  std::string endTimeStr = Common::Utils::formatISO8601();
  std::chrono::duration<double> testElapsed = testEnd - testStart;
  double testDurationSeconds = testElapsed.count();
  std::string testDurationFormatted = Common::Utils::formatDuration(testDurationSeconds);

  if (this->logLevel > LogLevel::QUIET && !isTuiActive()) {
    std::cout << "\nTest Results:\n";
    std::cout << "  Samples evaluated: " << result.numSamples << "\n";
    std::cout << "  Total loss:        " << result.totalLoss << "\n";
    std::cout << "  Average loss:      " << result.averageLoss << "\n";
    std::cout << "  Correct:           " << result.numCorrect << " / " << result.numSamples << "\n";
    std::cout << "  Accuracy:          " << std::fixed << std::setprecision(2) << result.accuracy << "%\n";
    std::cout.unsetf(std::ios_base::floatfield);

    if (!result.confusionMatrix.empty()) {
      const Common::ConfusionMatrix<float>& cm = result.confusionMatrix;
      std::cout << "\nConfusion Matrix (rows = actual, columns = predicted):\n";

      for (ulong c = 0; c < cm.numClasses; c++) {
        std::cout << "  Class " << c << ": TP=" << cm.truePositive[c] << " FP=" << cm.falsePositive[c]
                  << " FN=" << cm.falseNegative[c] << " TN=" << cm.trueNegative[c] << std::fixed << std::setprecision(4)
                  << " | P=" << cm.precision[c] << " R=" << cm.recall[c] << " F1=" << cm.f1Score[c]
                  << " support=" << cm.support[c] << "\n";
      }

      std::cout.unsetf(std::ios_base::floatfield);
      std::cout << std::fixed << std::setprecision(4);
      std::cout << "  Macro:     P=" << cm.macroPrecision << " R=" << cm.macroRecall << " F1=" << cm.macroF1 << "\n";
      std::cout << "  Micro:     P=" << cm.microPrecision << " R=" << cm.microRecall << " F1=" << cm.microF1 << "\n";
      std::cout << "  Weighted:  P=" << cm.weightedPrecision << " R=" << cm.weightedRecall << " F1=" << cm.weightedF1
                << "\n";
      std::cout.unsetf(std::ios_base::floatfield);
    }
  }

  QString outputPath = NN_CLI::RunnerUtils::resolveTestOutputPath(this->parser, inputFilePath);

  emit this->testFinished(result, testDurationSeconds, testDurationFormatted, outputPath.toStdString());

  return NN_CLI::RunnerUtils::writeTestOutput(result, outputPath, this->logLevel, startTimeStr, endTimeStr,
                                              testDurationSeconds, testDurationFormatted);
}

//===================================================================================================================//

int CNNRunner::predict()
{
  if (!this->parser.isSet("input")) {
    std::cerr << "Error: --input option is required for predict mode.\n";
    return 1;
  }

  QString inputPath = this->parser.value("input");
  QString outputPath = NN_CLI::RunnerUtils::resolvePredictOutputPath(this->parser, this->ioConfig);

  ulong displayProgressReports = (this->logLevel > LogLevel::QUIET) ? this->ioConfig.progressReports : 0;
  std::vector<CNN::Input<float>> inputs =
    CNNLoader::loadInputs(inputPath.toStdString(), this->coreConfig.inputShape, this->ioConfig, displayProgressReports);

  if (this->logLevel > LogLevel::QUIET && !isTuiActive())
    PredictSummary::printCNN(this->coreConfig, inputs.size(), inputPath.toStdString(), outputPath.toStdString());

  auto batchStart = std::chrono::system_clock::now();
  std::string startTimeStr = Common::Utils::formatISO8601();

  // The streaming predict API takes a provider that yields one batch at a
  // time. The inputs are already loaded into `inputs`, so the provider returns
  // a non-owning view over each batch slice (no per-input copy).
  auto sliceProvider = [&inputs](ulong batchSize, ulong batchIndex) {
    ulong start = batchIndex * batchSize;
    ulong end = std::min(start + batchSize, static_cast<ulong>(inputs.size()));

    if (start >= end)
      return CNN::InputsView<float>{};
    return CNN::InputsView<float>(inputs.data() + start, end - start);
  };

  Common::PredictResults<float> results = this->core->predict(inputs.size(), sliceProvider);

  auto batchEnd = std::chrono::system_clock::now();
  std::string endTimeStr = Common::Utils::formatISO8601();
  std::chrono::duration<double> batchElapsed = batchEnd - batchStart;
  double batchDurationSeconds = batchElapsed.count();
  std::string batchDurationFormatted = Common::Utils::formatDuration(batchDurationSeconds);

  emit this->predictFinished(results, inputs.size(), batchDurationSeconds, batchDurationFormatted,
                             outputPath.toStdString());

  return NN_CLI::RunnerUtils::writePredictOutput(results, outputPath, this->ioConfig, this->logLevel, startTimeStr,
                                                 endTimeStr, batchDurationSeconds, batchDurationFormatted,
                                                 inputs.size());
}

//===================================================================================================================//
//  Calibration
//===================================================================================================================//

int CNNRunner::calibrate()
{
  //-- CLI-only config (not in CalibrateConfig) ----------------------------
  const std::string& idImagesDir = this->parser.value("id-images").toStdString();
  const std::string oodDir = this->parser.isSet("ood-dir") ? this->parser.value("ood-dir").toStdString()
                                                           : (fs::current_path() / "extern-datasets" / "ood").string();
  QString configDir = QFileInfo(this->configPath).absoluteDir().absolutePath();
  QString outputDir = NN_CLI::RunnerUtils::resolveOutputDir(this->parser, configDir);
  const std::string outputPath = QDir(outputDir).filePath("threshold.json").toStdString();
  const ulong progressReports = this->ioConfig.progressReports;

  //-- Validate ID images directory ------------------------------------------
  if (!fs::exists(idImagesDir) || !fs::is_directory(idImagesDir)) {
    std::string errMsg = "Error: --id-images " + idImagesDir + " does not exist or is not a directory.";
    std::cerr << errMsg << "\n";
    emit this->logMessage(errMsg, true);
    return 1;
  }

  //-- Fetch OOD if needed ---------------------------------------------------
  if (this->coreConfig.calibrateConfig.fetchIfMissing && !NN_CLI::dirHasImages(oodDir)) {
    if (this->logLevel > LogLevel::QUIET && !isTuiActive()) {
      std::string msg = "OOD dir is empty \u2014 fetching DTD + Places365 + synthetic.\n";
      std::cout << msg;
      emit this->logMessage(msg, false);
    }

    NN_CLI::ensureOODDataset(oodDir, this->logLevel,
                             [this](const std::string& m, bool err) { emit this->logMessage(m, err); });
  } else if (!NN_CLI::dirHasImages(oodDir)) {
    std::string errMsg = "Error: --ood-dir " + oodDir + " has no images and --no-fetch was set.";
    std::cerr << errMsg << "\n";
    emit this->logMessage(errMsg, true);
    return 1;
  }

  //-- Gather + sample -------------------------------------------------------
  std::vector<std::string> idAll = NN_CLI::gatherImages(idImagesDir);
  std::vector<std::string> oodAll = NN_CLI::gatherImages(oodDir);

  if (idAll.empty()) {
    std::string errMsg = "Error: no images found under --id-images " + idImagesDir;
    std::cerr << errMsg << "\n";
    emit this->logMessage(errMsg, true);
    return 1;
  }

  if (oodAll.empty()) {
    std::string errMsg = "Error: no images found under --ood-dir " + oodDir;
    std::cerr << errMsg << "\n";
    emit this->logMessage(errMsg, true);
    return 1;
  }

  std::vector<std::string> idSample = NN_CLI::sampleImages(idAll, this->coreConfig.calibrateConfig.idSampleCount, 42);
  std::vector<std::string> oodSample =
    NN_CLI::sampleImages(oodAll, this->coreConfig.calibrateConfig.oodSampleCount, 42);

  if (this->logLevel > LogLevel::QUIET && !isTuiActive()) {
    std::string msg = "Sampled " + std::to_string(idSample.size()) + " ID images (of " + std::to_string(idAll.size()) +
                      " available)\n"
                      "Sampled " +
                      std::to_string(oodSample.size()) + " OOD images (of " + std::to_string(oodAll.size()) +
                      " available)\n\n";
    std::cout << msg;
    emit this->logMessage(msg, false);
  }

  //-- Predict + free-energy -------------------------------------------------
  auto t0 = std::chrono::system_clock::now();

  const auto& inputShape = this->coreConfig.inputShape;
  int targetC = static_cast<int>(inputShape.c);
  int targetH = static_cast<int>(inputShape.h);
  int targetW = static_cast<int>(inputShape.w);

  auto shape = inputShape;
  auto wrapFn = [shape](std::vector<float>&& flat) {
    CNN::Input<float> input(shape);
    input.data = std::move(flat);
    return input;
  };

  std::vector<std::vector<float>> idLogits = NN_CLI::runPredictImpl<CNN::Inputs<float>>(
    *this->core, idSample, "Predicting ID", targetC, targetH, targetW, progressReports, this->logLevel, wrapFn);
  std::vector<std::vector<float>> oodLogits = NN_CLI::runPredictImpl<CNN::Inputs<float>>(
    *this->core, oodSample, "Predicting OOD", targetC, targetH, targetW, progressReports, this->logLevel, wrapFn);

  std::vector<float> idEnergies, oodEnergies;
  idEnergies.reserve(idLogits.size());
  oodEnergies.reserve(oodLogits.size());

  for (const auto& l : idLogits)
    idEnergies.push_back(NN_CLI::computeFreeEnergy(l));

  for (const auto& l : oodLogits)
    oodEnergies.push_back(NN_CLI::computeFreeEnergy(l));

  std::sort(idEnergies.begin(), idEnergies.end());
  std::sort(oodEnergies.begin(), oodEnergies.end());

  //-- Write threshold.json --------------------------------------------------
  float freeEnergyThreshold = 0.0f;
  std::size_t idAccepted = 0;
  std::size_t oodRejected = 0;

  auto writeThreshold = [this, &freeEnergyThreshold, &idAccepted,
                         &oodRejected](const std::string& outputPath, const std::vector<float>& idSorted,
                                       const std::vector<float>& oodSorted, double idPercentile) {
    auto stats = [](const std::vector<float>& sorted, const std::vector<double>& ps) {
      nlohmann::ordered_json out;
      out["n"] = sorted.size();

      if (!sorted.empty()) {
        out["min"] = NN_CLI::roundTo(sorted.front(), 4);
        out["max"] = NN_CLI::roundTo(sorted.back(), 4);
      }

      double mean = 0.0;

      for (float v : sorted)
        mean += v;

      if (!sorted.empty())
        mean /= sorted.size();
      out["mean"] = NN_CLI::roundTo(mean, 4);

      for (double p : ps) {
        char key[16];
        std::snprintf(key, sizeof(key), "p%g", p);
        out[key] = NN_CLI::roundTo(NN_CLI::computePercentile(sorted, p), 4);
      }

      return out;
    };

    freeEnergyThreshold = NN_CLI::computePercentile(idSorted, idPercentile);

    for (float e : idSorted) {
      if (e <= freeEnergyThreshold)
        idAccepted++;
    }

    for (float e : oodSorted) {
      if (e > freeEnergyThreshold)
        oodRejected++;
    }

    nlohmann::ordered_json doc;
    doc["freeEnergyThreshold"] = NN_CLI::roundTo(freeEnergyThreshold, 4);
    doc["idPercentileUsed"] = idPercentile;
    doc["rule"] = "predicted_ood = (free_energy > freeEnergyThreshold)";
    doc["idStats"] = stats(idSorted, {1, 5, 50, 90, 95, 99});
    doc["oodStats"] = stats(oodSorted, {1, 5, 50, 95, 99});

    nlohmann::ordered_json conf;
    conf["idAccepted"] = idAccepted;
    conf["idRejected"] = idSorted.size() - idAccepted;
    conf["oodAccepted"] = oodSorted.size() - oodRejected;
    conf["oodRejected"] = oodRejected;
    conf["idAcceptanceRate"] = NN_CLI::roundTo(static_cast<double>(idAccepted) / idSorted.size(), 4);
    conf["oodRejectionRate"] = NN_CLI::roundTo(static_cast<double>(oodRejected) / oodSorted.size(), 4);
    doc["confusion"] = conf;

    std::ofstream f(outputPath);

    if (!f)
      throw std::runtime_error("Cannot write " + outputPath);

    f << doc.dump(2) << "\n";

    if (this->logLevel > LogLevel::QUIET && !isTuiActive())
      std::cout << doc.dump(2) << "\n";
  };

  writeThreshold(outputPath, idEnergies, oodEnergies, this->coreConfig.calibrateConfig.idPercentile);

  auto t1 = std::chrono::system_clock::now();
  std::chrono::duration<double> elapsed = t1 - t0;

  if (this->logLevel > LogLevel::QUIET && !isTuiActive()) {
    std::string doneMsg = "\nCalibration done in " + Common::Utils::formatDuration(elapsed.count()) +
                          "\nThreshold written to: " + outputPath + "\n";
    std::cout << doneMsg;
    emit this->logMessage(doneMsg, false);
  }

  CalibrateResult result;
  result.freeEnergyThreshold = freeEnergyThreshold;
  result.idPercentileUsed = this->coreConfig.calibrateConfig.idPercentile;
  result.idCount = idEnergies.size();
  result.oodCount = oodEnergies.size();
  result.idAccepted = idAccepted;
  result.oodRejected = oodRejected;
  result.idAcceptanceRate = idEnergies.empty() ? 0.0 : static_cast<double>(idAccepted) / idEnergies.size();
  result.oodRejectionRate = oodEnergies.empty() ? 0.0 : static_cast<double>(oodRejected) / oodEnergies.size();
  result.durationSeconds = elapsed.count();
  result.durationFormatted = Common::Utils::formatDuration(elapsed.count());
  result.outputPath = outputPath;
  emit this->calibrateFinished(result);

  return 0;
}

//===================================================================================================================//
//  Sample loading
//===================================================================================================================//

std::pair<CNN::Samples<float>, bool> CNNRunner::loadSamplesFromOptions(const std::string& modeName,
                                                                       QString& inputFilePath)
{
  const CNN::Shape3D& inputShape = this->coreConfig.inputShape;

  return NN_CLI::RunnerUtils::loadSamplesFromOptionsCommon<CNN::Samples<float>>(
    this->parser, this->logLevel, this->ioConfig, modeName, inputFilePath,
    [this, &inputShape](const std::string& path, ulong progressReports) {
      return CNNLoader::loadSamples(path, inputShape, this->ioConfig, progressReports);
    },

    [&inputShape](const std::string& dataPath, const std::string& labelsPath, ulong progressReports) {
      return Utils<float>::loadCNNIDX(dataPath, labelsPath, inputShape, progressReports);
    });
}

//===================================================================================================================//
//  Training helpers
//===================================================================================================================//

void CNNRunner::setupTrainCallback(const QString& inputFilePath, std::shared_ptr<CNN::Core<float>> validationCore,
                                   std::shared_ptr<Common::TrainMonitor<float>> trainMonitor,
                                   const DataLoader<CNN::Sample<float>>* validationDataLoader,
                                   const std::vector<ulong>* validationIndices)
{
  this->lastEpochLoss = 0.0f;

  ulong batchSize = this->coreConfig.trainConfig.batchSize;
  int totalEpochs = static_cast<int>(this->coreConfig.trainConfig.numEpochs);

  QString outputDir =
    NN_CLI::RunnerUtils::resolveOutputDir(this->parser, QFileInfo(inputFilePath).absoluteDir().filePath("output"));

  // Wire the per-phase timing profiler to the CNN library's timing signal.
  this->profiler.reset();
  QObject::connect(
    &this->core->getCoreSignals(), &CNN::CoreSignals::timing, this,
    [this](CNN::TimingPhase phase, CNN::TimingEvent event, int gpuIndex) {
      this->profiler.onEvent(phase, event, gpuIndex);
    },

    Qt::DirectConnection);

  if (this->parser.isSet("gpu-profile")) {
    QObject::connect(
      &this->core->getCoreSignals(), &CNN::CoreSignals::gpuProfile, this,
      [this](const std::vector<CNN::GpuPhaseProfile>& profiles, int gpuIndex) {
        this->profiler.onGpuProfile(profiles, gpuIndex);
      },

      Qt::DirectConnection);
  }

  if (this->parser.isSet("gpu-profile-dump")) {
    this->core->setGpuProfileDumpPath(this->parser.value("gpu-profile-dump").toStdString());
  }

  std::shared_ptr<CNN::SampleProvider<float>> validationProviderPtr;

  if (validationDataLoader && validationIndices && !validationIndices->empty()) {
    auto provider = validationDataLoader->makeSampleProvider({}, 0.0f, SampleLoadType::Validation, *validationIndices);
    validationProviderPtr = std::make_shared<CNN::SampleProvider<float>>(std::move(provider));
  }

  // Live progress: fires per batch from Core worker threads (DirectConnection
  // = synchronous on the emitting thread). Only drives the progress/timing
  // display — every epoch-boundary task lives in the epoch-completed connection.
  QObject::connect(
    &this->core->getCoreSignals(), &CNN::CoreSignals::trainProgress, this,
    [this, batchSize](ulong currentEpoch, ulong totalEpochs, ulong currentSample, ulong totalSamples, double epochLoss,
                      double sampleLoss, bool isNewBest, bool stoppedEarly, int gpuIndex, int totalGPUs) {
      Common::TrainProgressEvent<float> progress;
      progress.currentEpoch = currentEpoch;
      progress.totalEpochs = totalEpochs;
      progress.currentSample = currentSample;
      progress.totalSamples = totalSamples;
      progress.epochLoss = static_cast<float>(epochLoss);
      progress.sampleLoss = static_cast<float>(sampleLoss);
      progress.isNewBest = isNewBest;
      progress.stoppedEarly = stoppedEarly;
      progress.gpuIndex = gpuIndex;
      progress.totalGPUs = totalGPUs;
      this->handleTrainProgress(progress, batchSize);
    },

    Qt::DirectConnection);

  // Epoch-completed: fires once per epoch (after the epoch's record is
  // recorded) with the 0-based epoch index. DirectConnection = synchronous on
  // the Core worker thread, so validation/checkpointing/LR-scheduling complete
  // before the Core starts the next epoch.
  QObject::connect(
    &this->core->getCoreSignals(), &CNN::CoreSignals::epochCompleted, this,
    [this, outputDir, validationCore, trainMonitor, validationProviderPtr, validationIndices, totalEpochs](
      ulong epoch, ulong /*signalTotalEpochs*/, double /*signalEpochLoss*/, bool isNewBest, bool stoppedEarly) {
      QMutexLocker<QMutex> lock(&this->callbackMutex);

      // --- Checkpointing (every saveModelInterval completed epochs) ---
      // epoch + 1 is the count of completed epochs; checkpoint filenames stay
      // 1-based for human-facing numbering.
      if (this->ioConfig.saveModelInterval > 0 && (epoch + 1) % this->ioConfig.saveModelInterval == 0) {
        std::string checkpointPath = ModelSerializer::generateCheckpointPath(outputDir, epoch + 1, this->lastEpochLoss);
        ModelSerializer::saveCNNModelToPackage(checkpointPath, *this->core, this->coreConfig, this->ioConfig,
                                               this->augConfig, this->buildValidationMetadata());
      }

      // --- Validation ---
      bool isBest = false;
      bool monitorShouldStop = false;
      float valLoss = 0.0f;
      bool hasValLoss = false;
      Common::ConfusionMatrix<float> valConfusionMatrix;

      if (this->validationState.enabled && validationCore && validationProviderPtr && validationIndices &&
          epoch % this->validationState.checkInterval == 0) {
        ulong validationTotal = validationIndices->size();

        validationCore->setParameters(this->core->getParameters());
        validationCore->syncParametersToGPU();

        // Live "Validating" bar: route validation progress through the observer
        // instead of printing to stdout (which would corrupt the ncurses TUI).
        QObject::connect(
          &validationCore->getCoreSignals(), &CNN::CoreSignals::predictProgress, this,
          [this, validationTotal](ulong current, ulong) { emit this->validationProgress(current, validationTotal); },

          Qt::DirectConnection);

        auto validationResult = validationCore->test(validationTotal, *validationProviderPtr);

        this->validationState.lastValLoss = validationResult.averageLoss;
        valLoss = validationResult.averageLoss;
        hasValLoss = true;
        valConfusionMatrix = validationResult.confusionMatrix;

        if (validationResult.averageLoss < this->validationState.bestValidationLoss) {
          this->validationState.bestValidationLoss = validationResult.averageLoss;
          this->validationState.bestValEpoch = epoch;
        }

        if (trainMonitor) {
          monitorShouldStop =
            trainMonitor->checkEpoch(epoch, this->lastEpochLoss, std::optional<float>(validationResult.averageLoss));
          isBest = trainMonitor->isNewBest();
        }
      }

      bool isBestEpoch = (isBest || isNewBest);

      // --- Write the validation results into this epoch's history record ---
      // The core's internal monitor is disabled (NN-CLI monitors externally), so
      // it recorded isBest=false / hasValLoss=false. The just-completed epoch is
      // epochHistory.back() (the core appended it immediately before this call).
      // This MUST happen before the best-model save below, otherwise the saved
      // best model captures this epoch's record with placeholder defaults
      // (hasValLoss=false / isBest=false) even though validation just ran.
      auto& epochHistory = this->core->getTrainMetadata().epochHistory;
      float epochLearningRate = 0.0f;

      if (!epochHistory.empty()) {
        auto& lastRecord = epochHistory.back();
        lastRecord.isBest = isBestEpoch;
        lastRecord.hasValLoss = hasValLoss;
        lastRecord.valLoss = valLoss;
        lastRecord.valConfusionMatrix = valConfusionMatrix;
        lastRecord.hasValConfusionMatrix = hasValLoss;
        epochLearningRate = lastRecord.learningRate;
      }

      // --- Best model save ---
      if (isBestEpoch) {
        std::string bestPath = ModelSerializer::generateBestModelPath(outputDir);
        ModelSerializer::saveCNNModelToPackage(bestPath, *this->core, this->coreConfig, this->ioConfig, this->augConfig,
                                               this->buildValidationMetadata());
      }

      this->profiler.setEpoch(epoch + 1);

      // --- LR scheduler step (publishes the new LR for the next epoch) ---
      this->applyLearningRateScheduler(epoch, totalEpochs, hasValLoss, valLoss);

      // --- Observer notification — epoch completed ---
      std::string epochSummary = "Epoch " + std::to_string(epoch + 1) + "/" + std::to_string(totalEpochs) +
                                 " | Loss: " + std::to_string(this->lastEpochLoss);

      if (hasValLoss)
        epochSummary += " | ValLoss: " + std::to_string(valLoss);

      if (isBestEpoch)
        epochSummary += " | Best*";

      emit this->epochCompleted(static_cast<int>(epoch), totalEpochs, this->lastEpochLoss, hasValLoss, valLoss,
                                epochLearningRate, epochSummary);

      // --- Monitor stop requests ---
      if (monitorShouldStop) {
        std::string stopMsg = "[Monitor] Training stopped: " + trainMonitor->getStopReason();

        emit this->logMessage(stopMsg, false);
        this->core->requestStop();
      }

      if (stoppedEarly) {
        std::string stopMsg = "[Monitor] Training stopped: " + this->core->getTrainMetadata().stopReason;

        emit this->logMessage(stopMsg, false);
        this->core->requestStop();
      }
    },

    Qt::DirectConnection);
}

//===================================================================================================================//
//  Model saving (override from Runner base)
//===================================================================================================================//

void CNNRunner::doSaveModel(const std::string& outputPath)
{
  ModelSerializer::saveCNNModelToPackage(outputPath, *this->core, this->coreConfig, this->ioConfig, this->augConfig,
                                         this->buildValidationMetadata());
}

//===================================================================================================================//
//  Class weight computation — delegates to shared computeClassWeightsFromOutputs() in NN-CLI_Utils.hpp
//===================================================================================================================//
