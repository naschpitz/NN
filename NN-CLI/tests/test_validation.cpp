#include "test_helpers.hpp"
#include "NN-CLI_ANNLoader.hpp"
#include "NN-CLI_DataSplitter.hpp"
#include "NN-CLI_Loader.hpp"
#include "NN-CLI_ModelPackage.hpp"
#include "NN-CLI_ModelSerializer.hpp"

#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <vector>

using namespace NN_CLI;

//===================================================================================================================//

// Helper: create output vectors for N samples across numClasses.
// Distribution: class 0 gets 50% of samples, rest split evenly.
static std::vector<std::vector<float>> makeImbalancedOutputs(ulong count, ulong numClasses = 3)
{
  std::vector<std::vector<float>> outputs(count);

  for (ulong i = 0; i < count; i++) {
    outputs[i].assign(numClasses, 0.0f);

    if (i < count / 2)
      outputs[i][0] = 1.0f; // 50% class 0
    else
      outputs[i][1 + (i % (numClasses - 1))] = 1.0f; // rest split among 1..N-1
  }

  return outputs;
}

//===================================================================================================================//

static void testAutoValSizeThresholds()
{
  TestScope _t("testAutoValSizeThresholds");

  // Exact anchor points
  CHECK_NEAR(DataSplitter::computeAutoValSize(100), 0.20f, 0.001f, "100 → 20%");
  CHECK_NEAR(DataSplitter::computeAutoValSize(1000), 0.15f, 0.001f, "1k → 15%");
  CHECK_NEAR(DataSplitter::computeAutoValSize(10000), 0.10f, 0.001f, "10k → 10%");
  CHECK_NEAR(DataSplitter::computeAutoValSize(100000), 0.05f, 0.001f, "100k → 5%");
  CHECK_NEAR(DataSplitter::computeAutoValSize(1000000), 0.01f, 0.001f, "1M → 1%");

  // Smooth interpolation: midpoints should be between anchors, not cliff edges
  float mid1k10k = DataSplitter::computeAutoValSize(3162); // ~sqrt(1k*10k)
  CHECK(mid1k10k > 0.10f && mid1k10k < 0.15f, "3.2k is between 10% and 15%");

  float mid10k100k = DataSplitter::computeAutoValSize(31623); // ~sqrt(10k*100k)
  CHECK(mid10k100k > 0.05f && mid10k100k < 0.10f, "31.6k is between 5% and 10%");

  float mid100k1M = DataSplitter::computeAutoValSize(316228); // ~sqrt(100k*1M)
  CHECK(mid100k1M > 0.01f && mid100k1M < 0.05f, "316k is between 1% and 5%");

  // Monotonically decreasing
  CHECK(DataSplitter::computeAutoValSize(500) > DataSplitter::computeAutoValSize(5000), "500 > 5k ratio");
  CHECK(DataSplitter::computeAutoValSize(5000) > DataSplitter::computeAutoValSize(50000), "5k > 50k ratio");
  CHECK(DataSplitter::computeAutoValSize(50000) > DataSplitter::computeAutoValSize(500000), "50k > 500k ratio");

  // Clamping at boundaries
  CHECK_NEAR(DataSplitter::computeAutoValSize(10), 0.20f, 0.001f, "tiny → clamped to 20%");
  CHECK_NEAR(DataSplitter::computeAutoValSize(10000000), 0.01f, 0.001f, "10M → clamped to 1%");
}

//===================================================================================================================//

static void testStratifiedSplitBasic()
{
  TestScope _t("testStratifiedSplitBasic");

  // 100 samples, 3 classes: 50 class-0, 25 class-1, 25 class-2
  auto outputs = makeImbalancedOutputs(100, 3);
  DataSplit split = DataSplitter::stratifiedSplit(outputs, 0.20f);

  // Total should be preserved
  CHECK(split.trainIndices.size() + split.validationIndices.size() == 100, "total preserved");

  // Roughly 20% validation
  CHECK(split.validationIndices.size() >= 18 && split.validationIndices.size() <= 22, "~20% validation");

  // No duplicates
  std::vector<ulong> all;
  all.insert(all.end(), split.trainIndices.begin(), split.trainIndices.end());
  all.insert(all.end(), split.validationIndices.begin(), split.validationIndices.end());
  std::sort(all.begin(), all.end());

  for (ulong i = 1; i < all.size(); i++) {
    CHECK(all[i] != all[i - 1], "no duplicate indices");
  }
}

//===================================================================================================================//

static void testStratifiedSplitPreservesClassDistribution()
{
  TestScope _t("testStratifiedSplitPreservesClassDistribution");

  ulong numClasses = 4;
  ulong count = 200;
  auto outputs = makeImbalancedOutputs(count, numClasses);

  DataSplit split = DataSplitter::stratifiedSplit(outputs, 0.20f);

  // Count class distribution in train and val
  std::map<ulong, ulong> trainCounts, validationCounts, totalCounts;

  for (ulong idx : split.trainIndices) {
    const auto& out = outputs[idx];
    ulong cls = static_cast<ulong>(std::distance(out.begin(), std::max_element(out.begin(), out.end())));
    trainCounts[cls]++;
  }

  for (ulong idx : split.validationIndices) {
    const auto& out = outputs[idx];
    ulong cls = static_cast<ulong>(std::distance(out.begin(), std::max_element(out.begin(), out.end())));
    validationCounts[cls]++;
  }

  for (ulong i = 0; i < count; i++) {
    ulong cls =
      static_cast<ulong>(std::distance(outputs[i].begin(), std::max_element(outputs[i].begin(), outputs[i].end())));
    totalCounts[cls]++;
  }

  // Every class present in total should be present in both splits
  for (const auto& [cls, total] : totalCounts) {
    CHECK(trainCounts.count(cls) > 0, "class present in train split");
    CHECK(validationCounts.count(cls) > 0, "class present in validation split");

    // Val should be roughly 20% of each class (within ±2 samples due to rounding)
    ulong expectedVal = static_cast<ulong>(std::round(total * 0.20f));
    ulong actualVal = validationCounts[cls];
    CHECK(actualVal >= expectedVal - 2 && actualVal <= expectedVal + 2,
          "val count proportional for class " + std::to_string(cls));
  }
}

//===================================================================================================================//

static void testStratifiedSplitDeterministic()
{
  TestScope _t("testStratifiedSplitDeterministic");

  auto outputs = makeImbalancedOutputs(100, 3);

  DataSplit split1 = DataSplitter::stratifiedSplit(outputs, 0.15f, 42);
  DataSplit split2 = DataSplitter::stratifiedSplit(outputs, 0.15f, 42);

  CHECK(split1.trainIndices == split2.trainIndices, "train indices identical with same seed");
  CHECK(split1.validationIndices == split2.validationIndices, "val indices identical with same seed");

  // Different seed should produce different split
  DataSplit split3 = DataSplitter::stratifiedSplit(outputs, 0.15f, 99);
  CHECK(split3.validationIndices != split1.validationIndices, "different seed → different split");
}

//===================================================================================================================//

static void testStratifiedSplitEdgeCases()
{
  TestScope _t("testStratifiedSplitEdgeCases");

  // Single sample
  std::vector<std::vector<float>> single = {{1.0f, 0.0f}};
  DataSplit splitSingle = DataSplitter::stratifiedSplit(single, 0.20f);
  CHECK(splitSingle.trainIndices.size() + splitSingle.validationIndices.size() == 1, "single sample total preserved");

  // Zero ratio — all training
  auto outputs = makeImbalancedOutputs(50, 2);
  DataSplit splitZero = DataSplitter::stratifiedSplit(outputs, 0.0f);
  CHECK(splitZero.validationIndices.empty(), "zero ratio → no validation");
  CHECK(splitZero.trainIndices.size() == 50, "zero ratio → all training");

  // 100% ratio — all validation
  DataSplit splitAll = DataSplitter::stratifiedSplit(outputs, 1.0f);
  CHECK(splitAll.trainIndices.empty(), "100% ratio → no training");
  CHECK(splitAll.validationIndices.size() == 50, "100% ratio → all validation");
}

//===================================================================================================================//

static void testValidationConfigParsing()
{
  TestScope _t("testValidationConfigParsing");

  // Create a temp config file with validationConfig
  QString configPath = tempDir() + "/val_config_test.json";
  QFile file(configPath);
  file.open(QIODevice::WriteOnly);
  file.write(R"({
    "layers": [{"numNeurons": 4, "actvFunc": "relu"}],
    "train": {
      "numEpochs": 10,
      "learningRate": 0.01,
      "validation": {
        "enabled": false,
        "autoSize": false,
        "size": 0.25,
        "checkInterval": 5
      }
    }
  })");

  file.close();

  AugmentationConfig config = Loader::loadAugmentationConfig(configPath.toStdString());

  CHECK(config.validationConfig.enabled == false, "enabled parsed correctly");
  CHECK(config.validationConfig.autoSize == false, "autoSize parsed correctly");
  CHECK_NEAR(config.validationConfig.size, 0.25f, 0.001f, "size parsed correctly");
  CHECK(config.validationConfig.checkInterval == 5, "checkInterval parsed correctly");
}

//===================================================================================================================//

static void testValidationConfigDefaults()
{
  TestScope _t("testValidationConfigDefaults");

  // Config without validationConfig — should use defaults
  QString configPath = tempDir() + "/val_config_defaults.json";
  QFile file(configPath);
  file.open(QIODevice::WriteOnly);
  file.write(R"({
    "layers": [{"numNeurons": 4, "actvFunc": "relu"}],
    "train": {
      "numEpochs": 10,
      "learningRate": 0.01
    }
  })");

  file.close();

  AugmentationConfig config = Loader::loadAugmentationConfig(configPath.toStdString());

  CHECK(config.validationConfig.enabled == true, "default enabled is true");
  CHECK(config.validationConfig.autoSize == true, "default autoSize is true");
  CHECK_NEAR(config.validationConfig.size, 0.15f, 0.001f, "default size is 0.15");
  CHECK(config.validationConfig.checkInterval == 1, "default checkInterval is 1");
}

//===================================================================================================================//

static void writeSampleConfigFile(const QString& path, const std::string& content)
{
  QDir().mkpath(QFileInfo(path).absolutePath());

  QFile file(path);
  bool opened = file.open(QIODevice::WriteOnly);
  CHECK(opened, "open config for write: " + path.toStdString());

  if (!opened)
    return;

  file.write(QByteArray::fromStdString(content));
  file.close();
}

//===================================================================================================================//

static void testConfigSamplePathsResolveRelative()
{
  TestScope _t("testConfigSamplePathsResolveRelative");

  const std::string baseDir = (tempDir() + "/config_samples_relative").toStdString();
  const auto json = nlohmann::json::parse(R"({
    "layers": [{"numNeurons": 2, "actvFunc": "relu"}],
    "train": {
      "numEpochs": 1,
      "learningRate": 0.01,
      "samples": "manifests/train.json",
      "validation": {
        "samples": "manifests/val.json"
      }
    },

    "test": {
      "samples": "manifests/test.json"
    }
  })");

  auto trainConfig = Loader::loadTrainConfig(json, baseDir);
  auto testConfig = Loader::loadTestConfig(json, baseDir);
  auto augConfig = Loader::loadAugmentationConfig(json, baseDir);

  CHECK(trainConfig.samples == baseDir + "/manifests/train.json", "train.samples resolves against base dir");
  CHECK(augConfig.validationConfig.samples == baseDir + "/manifests/val.json",
        "train.validation.samples resolves against base dir");
  CHECK(testConfig.samples == baseDir + "/manifests/test.json", "test.samples resolves against base dir");
}

//===================================================================================================================//

static void testConfigSamplePathsAbsoluteUnchanged()
{
  TestScope _t("testConfigSamplePathsAbsoluteUnchanged");

  const std::string baseDir = (tempDir() + "/config_samples_base").toStdString();
  const std::string absDir = (tempDir() + "/config_samples_absolute").toStdString();
  nlohmann::json json;
  json["train"]["numEpochs"] = 1;
  json["train"]["learningRate"] = 0.01;
  json["train"]["samples"] = absDir + "/train.json";
  json["train"]["validation"]["samples"] = absDir + "/val.json";
  json["test"]["samples"] = absDir + "/test.json";

  auto trainConfig = Loader::loadTrainConfig(json, baseDir);
  auto testConfig = Loader::loadTestConfig(json, baseDir);
  auto augConfig = Loader::loadAugmentationConfig(json, baseDir);

  CHECK(trainConfig.samples == absDir + "/train.json", "absolute train.samples unchanged");
  CHECK(augConfig.validationConfig.samples == absDir + "/val.json", "absolute train.validation.samples unchanged");
  CHECK(testConfig.samples == absDir + "/test.json", "absolute test.samples unchanged");
}

//===================================================================================================================//

static void testConfigSamplePathsAbsentDefaults()
{
  TestScope _t("testConfigSamplePathsAbsentDefaults");

  const std::string baseDir = (tempDir() + "/config_samples_absent").toStdString();
  const auto json = nlohmann::json::parse(R"({
    "train": {"numEpochs": 3, "learningRate": 0.02},
    "test": {}
  })");

  auto trainConfig = Loader::loadTrainConfig(json, baseDir);
  auto testConfig = Loader::loadTestConfig(json, baseDir);
  auto augConfig = Loader::loadAugmentationConfig(json, baseDir);

  CHECK(trainConfig.samples.empty(), "absent train.samples stays empty");
  CHECK(testConfig.samples.empty(), "absent test.samples stays empty");
  CHECK(augConfig.validationConfig.samples.empty(), "absent train.validation.samples stays empty");

  // Existing defaults must be untouched.
  CHECK(trainConfig.numEpochs == 3, "numEpochs still parsed");
  CHECK(trainConfig.batchSize == 64, "default batchSize preserved");
  CHECK(trainConfig.shuffleSamples, "default shuffleSamples preserved");
  CHECK(testConfig.fetchSize == 64, "default test fetchSize preserved");
  CHECK(augConfig.validationConfig.enabled, "default validation enabled preserved");
  CHECK(augConfig.validationConfig.autoSize, "default validation autoSize preserved");
  CHECK_NEAR(augConfig.validationConfig.size, 0.15f, 0.001f, "default validation size preserved");
  CHECK(augConfig.validationConfig.checkInterval == 1, "default validation checkInterval preserved");
}

//===================================================================================================================//

static void testConfigSamplePathsFromConfigFile()
{
  TestScope _t("testConfigSamplePathsFromConfigFile");

  const QString configDir = tempDir() + "/config_samples_file";
  const QString configPath = configDir + "/config.json";
  writeSampleConfigFile(configPath, R"({
    "mode": "train",
    "device": "cpu",
    "numThreads": 1,
    "layers": [{"numNeurons": 2, "actvFunc": "relu"}, {"numNeurons": 2, "actvFunc": "sigmoid"}],
    "train": {
      "numEpochs": 1,
      "learningRate": 0.01,
      "samples": "train_manifest.json",
      "validation": {"samples": "val_manifest.json"}
    },

    "test": {"samples": "test_manifest.json"}
  })");

  const std::string configDirStr = configDir.toStdString();
  auto config = ANNLoader::loadModel(configPath.toStdString());

  CHECK(config.trainConfig.samples == configDirStr + "/train_manifest.json",
        "ANN train.samples resolves against config file directory");
  CHECK(config.testConfig.samples == configDirStr + "/test_manifest.json",
        "ANN test.samples resolves against config file directory");

  auto augConfig = Loader::loadAugmentationConfig(configPath.toStdString());
  CHECK(augConfig.validationConfig.samples == configDirStr + "/val_manifest.json",
        "validation.samples resolves against config file directory");
}

//===================================================================================================================//

static void testExistingFixtureWithoutSampleFields()
{
  TestScope _t("testExistingFixtureWithoutSampleFields");

  auto config = ANNLoader::loadModel(fixturePath("ann_train_config.json").toStdString());
  CHECK(config.trainConfig.numEpochs == 100, "fixture train config still parses");
  CHECK(config.trainConfig.samples.empty(), "fixture has no train.samples");
  CHECK(config.testConfig.samples.empty(), "fixture has no test.samples");

  auto augConfig = Loader::loadAugmentationConfig(fixturePath("ann_train_config.json").toStdString());
  CHECK(augConfig.validationConfig.samples.empty(), "fixture has no validation.samples");
  CHECK(augConfig.validationConfig.enabled, "fixture default validation enabled preserved");
}

//===================================================================================================================//

static void testTestSamplesPackageRoundTrip()
{
  TestScope _t("testTestSamplesPackageRoundTrip");

  const QString packageDir = tempDir() + "/config_samples_package";
  const QString configPath = packageDir + "/config.json";
  writeSampleConfigFile(configPath, R"({
    "mode": "train",
    "device": "cpu",
    "numThreads": 1,
    "layers": [{"numNeurons": 2, "actvFunc": "relu"}, {"numNeurons": 2, "actvFunc": "sigmoid"}],
    "train": {
      "numEpochs": 1,
      "learningRate": 0.01,
      "samples": "train_manifest.json",
      "validation": {"samples": "val_manifest.json"}
    },

    "test": {"samples": "test_manifest.json"}
  })");

  // Loading the training config resolves test.samples before the package is written.
  auto loadedConfig = ANNLoader::loadModel(configPath.toStdString());
  const std::string resolvedTestSamples = loadedConfig.testConfig.samples;
  CHECK(resolvedTestSamples == packageDir.toStdString() + "/test_manifest.json", "test.samples resolved before save");

  auto core = ANN::Core<float>::makeCore(loadedConfig);
  CHECK(core != nullptr, "ANN core created for package save");

  if (core == nullptr)
    return;

  const std::string packagePath = (packageDir + "/model.nnmodel").toStdString();
  IOConfig ioConfig;
  AugmentationConfig augConfig;
  ValidationMetadata validationMeta;
  ModelSerializer::saveANNModelToPackage(packagePath, *core, loadedConfig, ioConfig, augConfig, validationMeta);

  CHECK(QFile::exists(QString::fromStdString(packagePath)), "package written");

  const std::string jsonStr = ModelPackage::readJsonFromPackage(packagePath);
  const auto packageJson = nlohmann::json::parse(jsonStr);
  const std::vector<char> binData = ModelPackage::readBinaryFromPackage(packagePath);

  CHECK(packageJson.contains("test") && packageJson.at("test").contains("samples"), "model.json carries test.samples");
  CHECK(packageJson.at("test").at("samples").get<std::string>() == resolvedTestSamples,
        "model.json serializes resolved test.samples");

  // Loading the package keeps the absolute resolved path.
  auto packageConfig =
    ANNLoader::loadModelPackage(packageJson, binData, std::nullopt, std::nullopt, packageDir.toStdString());
  CHECK(packageConfig.testConfig.samples == resolvedTestSamples, "package load round-trips resolved test.samples");

  // Relative embedded paths resolve against the package directory.
  nlohmann::json relativeJson = packageJson;
  relativeJson["test"]["samples"] = "embedded_test.json";
  relativeJson["train"]["samples"] = "embedded_train.json";
  relativeJson["train"]["validation"]["samples"] = "embedded_val.json";

  const std::string packageDirStr = packageDir.toStdString();
  auto relativeConfig = ANNLoader::loadModelPackage(relativeJson, binData, std::nullopt, std::nullopt, packageDirStr);
  CHECK(relativeConfig.testConfig.samples == packageDirStr + "/embedded_test.json",
        "embedded test.samples resolves against package directory");
  CHECK(relativeConfig.trainConfig.samples == packageDirStr + "/embedded_train.json",
        "embedded train.samples resolves against package directory");

  auto relativeAug = Loader::loadAugmentationConfig(relativeJson, packageDirStr);
  CHECK(relativeAug.validationConfig.samples == packageDirStr + "/embedded_val.json",
        "embedded validation.samples resolves against package directory");

  // Configs without test.samples do not gain a samples key in model.json.
  auto noSamplesConfig = loadedConfig;
  noSamplesConfig.testConfig.samples.clear();
  const std::string noSamplesPackagePath = (packageDir + "/model_no_samples.nnmodel").toStdString();
  ModelSerializer::saveANNModelToPackage(noSamplesPackagePath, *core, noSamplesConfig, ioConfig, augConfig,
                                         validationMeta);

  const auto noSamplesJson = nlohmann::json::parse(ModelPackage::readJsonFromPackage(noSamplesPackagePath));
  CHECK(!noSamplesJson.at("test").contains("samples"), "model.json omits test.samples when absent");
}

//===================================================================================================================//
// External validation (--val-samples / train.validation.samples) tests.
//===================================================================================================================//

static void writeManifestFile(const QString& path, ulong count, ulong inputSize)
{
  nlohmann::json manifest;
  manifest["samples"] = nlohmann::json::array();

  for (ulong i = 0; i < count; i++) {
    bool classOne = (i % 2) == 1;
    nlohmann::json input = nlohmann::json::array();

    for (ulong j = 0; j < inputSize; j++) {
      float value = (j % 2 == 0) ? (classOne ? 0.85f : 0.15f) : (classOne ? 0.75f : 0.25f);
      input.push_back(value + 0.001f * static_cast<float>(i));
    }

    nlohmann::json output = nlohmann::json::array();
    output.push_back(classOne ? 0.0f : 1.0f);
    output.push_back(classOne ? 1.0f : 0.0f);
    manifest["samples"].push_back({{"input", input}, {"output", output}});
  }

  writeSampleConfigFile(path, manifest.dump(2));
}

//===================================================================================================================//

static nlohmann::json makeValidationTestAnnConfig(ulong numEpochs)
{
  nlohmann::json config;
  config["mode"] = "train";
  config["device"] = "cpu";
  config["progressReports"] = 0;
  config["saveModelInterval"] = 0;

  config["layers"] = nlohmann::json::array();
  config["layers"].push_back({{"numNeurons", 2}, {"actvFunc", "relu"}});
  config["layers"].push_back({{"numNeurons", 8}, {"actvFunc", "relu"}});
  config["layers"].push_back({{"numNeurons", 2}, {"actvFunc", "sigmoid"}});
  config["costFunction"]["type"] = "crossEntropy";

  config["train"]["numEpochs"] = numEpochs;
  config["train"]["batchSize"] = 16;
  config["train"]["learningRate"] = 0.05;
  config["train"]["shuffleSeed"] = 42;
  config["train"]["validation"]["enabled"] = false;
  config["train"]["validation"]["autoSize"] = false;
  config["train"]["validation"]["size"] = 0.25;
  config["train"]["validation"]["checkInterval"] = 1;
  return config;
}

//===================================================================================================================//

static nlohmann::json makeValidationTestCnnConfig(ulong numEpochs)
{
  nlohmann::json config;
  config["mode"] = "train";
  config["device"] = "cpu";
  config["progressReports"] = 0;
  config["saveModelInterval"] = 0;

  config["inputShape"]["c"] = 1;
  config["inputShape"]["h"] = 4;
  config["inputShape"]["w"] = 4;

  config["convolutionalLayers"] = nlohmann::json::array();
  config["convolutionalLayers"].push_back({{"type", "conv"},
                                           {"numFilters", 1},
                                           {"filterH", 3},
                                           {"filterW", 3},
                                           {"strideY", 1},
                                           {"strideX", 1},
                                           {"slidingStrategy", "valid"}});
  config["convolutionalLayers"].push_back({{"type", "relu"}});
  config["convolutionalLayers"].push_back({{"type", "flatten"}});

  config["denseLayers"] = nlohmann::json::array();
  config["denseLayers"].push_back({{"numNeurons", 2}, {"actvFunc", "sigmoid"}});

  config["train"]["numEpochs"] = numEpochs;
  config["train"]["batchSize"] = 16;
  config["train"]["learningRate"] = 0.05;
  config["train"]["shuffleSeed"] = 42;
  config["train"]["validation"]["enabled"] = false;
  config["train"]["validation"]["autoSize"] = false;
  config["train"]["validation"]["size"] = 0.25;
  config["train"]["validation"]["checkInterval"] = 1;
  return config;
}

//===================================================================================================================//

static void addValidationTestMonitor(nlohmann::json& config, ulong patience, double minDelta)
{
  config["train"]["monitoring"]["enabled"] = true;
  config["train"]["monitoring"]["checkInterval"] = 1;
  config["train"]["monitoring"]["patience"] = patience;
  config["train"]["monitoring"]["metrics"]["lossStagnation"]["enabled"] = true;
  config["train"]["monitoring"]["metrics"]["lossStagnation"]["minDelta"] = minDelta;
  config["train"]["monitoring"]["metrics"]["lossExplosion"]["enabled"] = false;
  config["train"]["monitoring"]["metrics"]["lossExplosion"]["threshold"] = 5.0;
}

//===================================================================================================================//

static QJsonObject readTrainMetadata(const QString& outputDir, QString& modelPath)
{
  modelPath = findTrainedModel(outputDir);
  CHECK(!modelPath.isEmpty(), "trained model exists in " + outputDir.toStdString());

  if (modelPath.isEmpty())
    return {};

  QJsonObject root = readModelJsonFromPackage(modelPath);
  CHECK(!root.isEmpty(), "trained model.json readable");
  return root.value("trainMetadata").toObject();
}

//===================================================================================================================//

static void testExternalValidationOverridesDisabledAndNoSplit()
{
  TestScope _t("testExternalValidationOverridesDisabledAndNoSplit");

  const QString dir = tempDir() + "/external_val_basic";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(valPath, 3, 2);
  writeSampleConfigFile(configPath, makeValidationTestAnnConfig(2).dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--val-samples", valPath, "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "external validation train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 3, "numValidationSamples equals external manifest size");
  CHECK(md.value("numSamples").toInt() == 8, "training uses full training manifest (no internal split)");

  QJsonArray epochs = md.value("epochs").toArray();
  CHECK(epochs.size() == 2, "training ran configured epochs");
  bool allHaveValLoss = epochs.size() == 2;

  for (const auto& epoch : epochs) {
    if (!epoch.toObject().value("hasValLoss").toBool())
      allHaveValLoss = false;
  }

  CHECK(allHaveValLoss, "external validation runs every epoch despite validation.enabled=false");
}

//===================================================================================================================//

static void testExternalValidationConfigAndCliPrecedence()
{
  TestScope _t("testExternalValidationConfigAndCliPrecedence");

  const QString dir = tempDir() + "/external_val_config";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString configValPath = dir + "/val_config.json";
  const QString cliValPath = dir + "/val_cli.json";
  const QString configPath = dir + "/config.json";

  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(configValPath, 3, 2);
  writeManifestFile(cliValPath, 4, 2);

  auto config = makeValidationTestAnnConfig(2);
  config["train"]["validation"]["samples"] = "val_config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  // Config train.validation.samples works when --val-samples is absent.
  const QString configOutDir = dir + "/out_config";
  auto configResult = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                                "--output", configOutDir, "--log-level", "quiet"});
  CHECK(configResult.exitCode == 0,
        "config external validation train exit 0; stderr: " + configResult.stdErr.toStdString());

  QString configModelPath;
  QJsonObject configMd = readTrainMetadata(configOutDir, configModelPath);
  CHECK(configMd.value("numValidationSamples").toInt() == 3,
        "config train.validation.samples drives validation (3 samples)");
  bool configHasValLoss = configMd.value("epochs").toArray().size() == 2;

  for (const auto& epoch : configMd.value("epochs").toArray()) {
    if (!epoch.toObject().value("hasValLoss").toBool())
      configHasValLoss = false;
  }

  CHECK(configHasValLoss, "config train.validation.samples overrides validation.enabled=false");

  // CLI --val-samples wins over config train.validation.samples.
  const QString cliOutDir = dir + "/out_cli";
  auto cliResult = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                             "--val-samples", cliValPath, "--output", cliOutDir, "--log-level", "quiet"});
  CHECK(cliResult.exitCode == 0, "CLI external validation train exit 0; stderr: " + cliResult.stdErr.toStdString());

  QString cliModelPath;
  QJsonObject cliMd = readTrainMetadata(cliOutDir, cliModelPath);
  CHECK(cliMd.value("numValidationSamples").toInt() == 4, "CLI --val-samples wins over config validation.samples");
}

//===================================================================================================================//

static void testExternalValidationDrivesMonitorAndBestModel()
{
  TestScope _t("testExternalValidationDrivesMonitorAndBestModel");

  const QString dir = tempDir() + "/external_val_monitor";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(valPath, 3, 2);

  auto config = makeValidationTestAnnConfig(3);
  addValidationTestMonitor(config, 10, 0.0);
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--val-samples", valPath, "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "monitor external validation train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 3, "monitor sees external validation sample count");
  CHECK(!findBestModel(outDir).isEmpty(), "best_model saved from external validation loss");

  QJsonArray epochs = md.value("epochs").toArray();
  CHECK(epochs.size() == 3, "all 3 epochs validated");

  double minValLoss = std::numeric_limits<double>::max();
  int minValEpoch = -1;
  double lastValLoss = 0.0;

  for (int i = 0; i < epochs.size(); i++) {
    QJsonObject epoch = epochs.at(i).toObject();
    double valLoss = epoch.value("valLoss").toDouble();
    lastValLoss = valLoss;

    if (epoch.value("hasValLoss").toBool() && valLoss < minValLoss) {
      minValLoss = valLoss;
      minValEpoch = i;
    }
  }

  CHECK(md.contains("bestValidationLoss"), "trainMetadata has bestValidationLoss");
  CHECK(md.contains("bestValidationEpoch"), "trainMetadata has bestValidationEpoch");
  CHECK(md.contains("finalValidationLoss"), "trainMetadata has finalValidationLoss");
  CHECK(std::fabs(md.value("bestValidationLoss").toDouble() - minValLoss) < 1e-5,
        "bestValidationLoss equals min external validation loss");
  CHECK(md.value("bestValidationEpoch").toInt() == minValEpoch, "bestValidationEpoch equals min val-loss epoch");
  CHECK(std::fabs(md.value("finalValidationLoss").toDouble() - lastValLoss) < 1e-5,
        "finalValidationLoss equals last epoch external validation loss");

  // The final validation loss must match evaluating the saved model on the external manifest.
  const QString testOutDir = dir + "/out_test";
  auto testResult = runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--samples", valPath,
                              "--output", testOutDir, "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "test on external manifest exit 0; stderr: " + testResult.stdErr.toStdString());

  const QString testJsonPath = QDir(testOutDir).filePath("test_" + QFileInfo(valPath).completeBaseName() + ".json");
  QFile testFile(testJsonPath);
  CHECK(testFile.open(QIODevice::ReadOnly), "test output JSON readable");
  QJsonObject testRoot = QJsonDocument::fromJson(testFile.readAll()).object();
  testFile.close();
  double testAverageLoss = testRoot.value("metrics").toObject().value("averageLoss").toDouble();
  CHECK(std::fabs(testAverageLoss - md.value("finalValidationLoss").toDouble()) < 1e-3,
        "external validation loss matches test evaluation on the external manifest");
}

//===================================================================================================================//

static void testExternalValidationEarlyStopping()
{
  TestScope _t("testExternalValidationEarlyStopping");

  const QString dir = tempDir() + "/external_val_early_stop";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(valPath, 3, 2);

  auto config = makeValidationTestAnnConfig(5);
  // Huge minDelta makes epoch 1 a stagnation even if the external validation loss improves slightly.
  addValidationTestMonitor(config, 1, 1000000.0);
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--val-samples", valPath, "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "early-stop train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 3, "early-stop run uses external validation count");

  QJsonArray epochs = md.value("epochs").toArray();
  CHECK(epochs.size() == 2, "monitor early-stopped on external validation loss after 2 epochs (of 5)");
}

//===================================================================================================================//

static void testExternalValidationWithAugmentation()
{
  TestScope _t("testExternalValidationWithAugmentation");

  const QString dir = tempDir() + "/external_val_augment";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(valPath, 3, 2);

  auto config = makeValidationTestAnnConfig(1);
  config["train"]["augmentationFactor"] = 2;
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--val-samples", valPath, "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "augmented external-validation train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 3, "validation manifest is not augmented");
  CHECK(md.value("numSamples").toInt() == 16, "full training manifest is augmented (8 -> 16 samples)");
}

//===================================================================================================================//

static void testInternalValidationStillUsesSplit()
{
  TestScope _t("testInternalValidationStillUsesSplit");

  const QString dir = tempDir() + "/internal_val_unchanged";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 8, 2);

  auto config = makeValidationTestAnnConfig(2);
  config["train"]["validation"]["enabled"] = true;
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "internal validation train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 2, "internal split still produces 2 validation samples");
  CHECK(md.value("numSamples").toInt() == 6, "internal split still leaves 6 training samples");
}

//===================================================================================================================//

static void testExternalValidationCNNRunner()
{
  TestScope _t("testExternalValidationCNNRunner");

  const QString dir = tempDir() + "/external_val_cnn";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";
  const QString outDir = dir + "/out";

  writeManifestFile(trainPath, 4, 16);
  writeManifestFile(valPath, 3, 16);

  auto config = makeValidationTestCnnConfig(2);
  addValidationTestMonitor(config, 10, 0.0);
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath,
                          "--val-samples", valPath, "--output", outDir, "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "CNN external-validation train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(outDir, modelPath);
  CHECK(md.value("numValidationSamples").toInt() == 3, "CNN numValidationSamples equals external manifest size");
  CHECK(md.value("numSamples").toInt() == 4, "CNN trains on full training manifest (no internal split)");
  CHECK(!findBestModel(outDir).isEmpty(), "CNN best_model saved from external validation loss");

  QJsonArray epochs = md.value("epochs").toArray();
  CHECK(epochs.size() == 2, "CNN ran configured epochs");
  bool allHaveValLoss = epochs.size() == 2;

  for (const auto& epoch : epochs) {
    if (!epoch.toObject().value("hasValLoss").toBool())
      allHaveValLoss = false;
  }

  CHECK(allHaveValLoss, "CNN external validation runs every epoch despite validation.enabled=false");
}

//===================================================================================================================//

static void testExternalValidationErrors()
{
  TestScope _t("testExternalValidationErrors");

  const QString dir = tempDir() + "/external_val_errors";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString trainPath = dir + "/train_manifest.json";
  const QString valPath = dir + "/val_manifest.json";
  const QString configPath = dir + "/config.json";

  writeManifestFile(trainPath, 4, 2);
  writeManifestFile(valPath, 2, 2);
  writeSampleConfigFile(configPath, makeValidationTestAnnConfig(1).dump(2));

  auto missingResult =
    runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", trainPath, "--val-samples",
              dir + "/missing_val_manifest.json", "--output", dir + "/out_missing", "--log-level", "quiet"});
  CHECK(missingResult.exitCode == 1, "missing external validation file exits 1");
  CHECK(missingResult.stdErr.contains("Failed to load external validation samples"),
        "missing external validation file gives a clear error");

  auto outsideTrainResult =
    runNNCLI({"--mode", "test", "--model-package", dir + "/fake.nnmodel", "--val-samples", valPath});
  CHECK(outsideTrainResult.exitCode == 1, "--val-samples outside train mode exits 1");
  CHECK(outsideTrainResult.stdErr.contains("--val-samples can only be used in train mode"),
        "--val-samples outside train mode gives a clear error");
}

//===================================================================================================================//
// Config sample-path fallback tests (train.samples / test.samples).
//===================================================================================================================//

static int readTestOutputNumSamples(const QString& outputJsonPath)
{
  QFile file(outputJsonPath);

  if (!file.open(QIODevice::ReadOnly))
    return -1;

  QJsonObject root = QJsonDocument::fromJson(file.readAll()).object();
  file.close();
  return root.value("metrics").toObject().value("numSamples").toInt();
}

//===================================================================================================================//

static void appendBigEndianU32(QByteArray& buffer, quint32 value)
{
  buffer.append(static_cast<char>((value >> 24) & 0xff));
  buffer.append(static_cast<char>((value >> 16) & 0xff));
  buffer.append(static_cast<char>((value >> 8) & 0xff));
  buffer.append(static_cast<char>(value & 0xff));
}

//===================================================================================================================//

static void writeTinyIdxFiles(const QString& dir, ulong count, QString& imagesPath, QString& labelsPath)
{
  QDir().mkpath(dir);
  imagesPath = dir + "/tiny-images.idx3-ubyte";
  labelsPath = dir + "/tiny-labels.idx1-ubyte";

  QByteArray images;
  appendBigEndianU32(images, 0x00000803);
  appendBigEndianU32(images, static_cast<quint32>(count));
  appendBigEndianU32(images, 2);
  appendBigEndianU32(images, 2);

  for (ulong i = 0; i < count; i++) {
    for (ulong p = 0; p < 4; p++)
      images.append(static_cast<char>((i * 17 + p * 31) % 256));
  }

  QFile imageFile(imagesPath);
  CHECK(imageFile.open(QIODevice::WriteOnly), "write tiny IDX images");

  if (imageFile.isOpen()) {
    imageFile.write(images);
    imageFile.close();
  }

  QByteArray labels;
  appendBigEndianU32(labels, 0x00000801);
  appendBigEndianU32(labels, static_cast<quint32>(count));

  for (ulong i = 0; i < count; i++)
    labels.append(static_cast<char>(i % 2));

  QFile labelFile(labelsPath);
  CHECK(labelFile.open(QIODevice::WriteOnly), "write tiny IDX labels");

  if (labelFile.isOpen()) {
    labelFile.write(labels);
    labelFile.close();
  }
}

//===================================================================================================================//

static void testConfigSamplesTrainFallbackAndOutputNaming()
{
  TestScope _t("testConfigSamplesTrainFallbackAndOutputNaming");

  const QString dir = tempDir() + "/config_samples_train_fallback";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  writeManifestFile(manifestDir + "/train_data.json", 8, 2);

  auto config = makeValidationTestAnnConfig(1);
  config["train"]["samples"] = "manifests/train_data.json";
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  auto result = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--log-level", "quiet"});
  CHECK(result.exitCode == 0, "config-only train exit 0; stderr: " + result.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(manifestDir + "/output", modelPath);
  CHECK(md.value("numSamples").toInt() == 8, "train.samples fallback loads the config manifest");
  CHECK(!QDir(dir + "/output").exists(), "train output is not written under the config directory");
}

//===================================================================================================================//

static void testConfigSamplesTestFallbackAndOutputNaming()
{
  TestScope _t("testConfigSamplesTestFallbackAndOutputNaming");

  const QString dir = tempDir() + "/config_samples_test_fallback";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  writeManifestFile(manifestDir + "/train_data.json", 8, 2);
  writeManifestFile(manifestDir + "/eval_data.json", 4, 2);

  auto config = makeValidationTestAnnConfig(1);
  config["train"]["samples"] = "manifests/train_data.json";
  config["test"]["samples"] = "manifests/eval_data.json";
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  const QString trainOut = dir + "/train_out";
  auto trainResult = runNNCLI(
    {"--model", configPath, "--mode", "train", "--device", "cpu", "--output", trainOut, "--log-level", "quiet"});
  CHECK(trainResult.exitCode == 0, "train for package exit 0; stderr: " + trainResult.stdErr.toStdString());

  const QString modelPath = findTrainedModel(trainOut);
  CHECK(!modelPath.isEmpty(), "trained package exists");

  if (modelPath.isEmpty())
    return;

  // No --samples and no --output: test.samples comes from the package config.
  auto testResult =
    runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "config-only test exit 0; stderr: " + testResult.stdErr.toStdString());

  const QString expectedOutput = manifestDir + "/output/test_eval_data.json";
  CHECK(QFile::exists(expectedOutput), "config test.samples fallback writes output under the manifest directory");
  CHECK(readTestOutputNumSamples(expectedOutput) == 4, "config test.samples fallback tests the config manifest");
  CHECK(!QDir(dir + "/output").exists(), "test output is not written under the config directory");
}

//===================================================================================================================//

static void testConfigSamplesCliOverrides()
{
  TestScope _t("testConfigSamplesCliOverrides");

  const QString dir = tempDir() + "/config_samples_cli_overrides";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  writeManifestFile(manifestDir + "/train_config_data.json", 4, 2);
  writeManifestFile(manifestDir + "/train_cli_data.json", 8, 2);
  writeManifestFile(manifestDir + "/eval_config_data.json", 2, 2);
  writeManifestFile(manifestDir + "/eval_cli_data.json", 4, 2);

  auto config = makeValidationTestAnnConfig(1);
  config["train"]["samples"] = "manifests/train_config_data.json";
  config["test"]["samples"] = "manifests/eval_config_data.json";
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  const QString trainOut = dir + "/train_out";
  auto trainResult = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples",
                               manifestDir + "/train_cli_data.json", "--output", trainOut, "--log-level", "quiet"});
  CHECK(trainResult.exitCode == 0, "train with CLI --samples exit 0; stderr: " + trainResult.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(trainOut, modelPath);
  CHECK(md.value("numSamples").toInt() == 8, "train --samples overrides config train.samples");

  if (modelPath.isEmpty())
    return;

  const QString testOut = dir + "/test_out";
  auto testResult = runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--samples",
                              manifestDir + "/eval_cli_data.json", "--output", testOut, "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "test with CLI --samples exit 0; stderr: " + testResult.stdErr.toStdString());
  CHECK(readTestOutputNumSamples(testOut + "/test_eval_cli_data.json") == 4,
        "test --samples overrides config test.samples");
}

//===================================================================================================================//

static void testConfigSamplesAbsolutePaths()
{
  TestScope _t("testConfigSamplesAbsolutePaths");

  const QString dir = tempDir() + "/config_samples_absolute_paths";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  const QString trainPath = manifestDir + "/train_data.json";
  const QString evalPath = manifestDir + "/eval_abs_data.json";
  writeManifestFile(trainPath, 8, 2);
  writeManifestFile(evalPath, 3, 2);

  auto config = makeValidationTestAnnConfig(1);
  config["train"]["samples"] = trainPath.toStdString();
  config["test"]["samples"] = evalPath.toStdString();
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  const QString trainOut = dir + "/train_out";
  auto trainResult = runNNCLI(
    {"--model", configPath, "--mode", "train", "--device", "cpu", "--output", trainOut, "--log-level", "quiet"});
  CHECK(trainResult.exitCode == 0, "absolute train.samples exit 0; stderr: " + trainResult.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(trainOut, modelPath);
  CHECK(md.value("numSamples").toInt() == 8, "absolute train.samples fallback works");

  if (modelPath.isEmpty())
    return;

  auto testResult =
    runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "absolute test.samples exit 0; stderr: " + testResult.stdErr.toStdString());
  const QString expectedOutput = manifestDir + "/output/test_eval_abs_data.json";
  CHECK(QFile::exists(expectedOutput), "absolute test.samples fallback writes under the manifest directory");
  CHECK(readTestOutputNumSamples(expectedOutput) == 3, "absolute test.samples fallback tests the config manifest");
}

//===================================================================================================================//

static void testConfigSamplesMissingErrors()
{
  TestScope _t("testConfigSamplesMissingErrors");

  const QString dir = tempDir() + "/config_samples_missing_errors";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  writeManifestFile(manifestDir + "/train_data.json", 4, 2);

  // No config field and no CLI sample options: keep the existing missing-samples error,
  // now mentioning the config fallback.
  auto noFallbackConfig = makeValidationTestAnnConfig(1);
  const QString noFallbackPath = dir + "/config_no_samples.json";
  writeSampleConfigFile(noFallbackPath, noFallbackConfig.dump(2));
  auto noFallbackResult =
    runNNCLI({"--model", noFallbackPath, "--mode", "train", "--device", "cpu", "--log-level", "quiet"});
  CHECK(noFallbackResult.exitCode == 1, "missing train samples exit 1");
  CHECK(noFallbackResult.stdErr.contains("requires either --samples (JSON) or --idx-data and --idx-labels (IDX)"),
        "missing train samples keeps the existing error prefix");
  CHECK(noFallbackResult.stdErr.contains("train.samples"), "missing train samples error mentions train.samples");

  // Config train.samples pointing to a missing file.
  auto missingTrainConfig = makeValidationTestAnnConfig(1);
  missingTrainConfig["train"]["samples"] = "manifests/missing_train_data.json";
  const QString missingTrainPath = dir + "/config_missing_train.json";
  writeSampleConfigFile(missingTrainPath, missingTrainConfig.dump(2));
  auto missingTrainResult =
    runNNCLI({"--model", missingTrainPath, "--mode", "train", "--device", "cpu", "--log-level", "quiet"});
  CHECK(missingTrainResult.exitCode == 1, "missing config train manifest exits 1");
  CHECK(missingTrainResult.stdErr.contains("Failed to open samples file"),
        "missing config train manifest gives a clear open error");

  // Train a package without test.samples for the test-mode missing-sample checks.
  auto packageConfig = makeValidationTestAnnConfig(1);
  packageConfig["train"]["samples"] = "manifests/train_data.json";
  const QString packageConfigPath = dir + "/config_package.json";
  writeSampleConfigFile(packageConfigPath, packageConfig.dump(2));
  const QString packageOut = dir + "/package_out";
  auto packageTrain = runNNCLI({"--model", packageConfigPath, "--mode", "train", "--device", "cpu", "--output",
                                packageOut, "--log-level", "quiet"});
  CHECK(packageTrain.exitCode == 0, "package train exit 0; stderr: " + packageTrain.stdErr.toStdString());
  const QString packagePath = findTrainedModel(packageOut);
  CHECK(!packagePath.isEmpty(), "package without test.samples exists");

  if (packagePath.isEmpty())
    return;

  auto missingTestField =
    runNNCLI({"--model-package", packagePath, "--mode", "test", "--device", "cpu", "--log-level", "quiet"});
  CHECK(missingTestField.exitCode == 1, "missing config test.samples exits 1");
  CHECK(missingTestField.stdErr.contains("test.samples"), "missing test.samples error mentions test.samples");

  // Config test.samples pointing to a missing file.
  auto missingTestConfig = makeValidationTestAnnConfig(1);
  missingTestConfig["train"]["samples"] = "manifests/train_data.json";
  missingTestConfig["test"]["samples"] = "manifests/missing_eval_data.json";
  const QString missingTestConfigPath = dir + "/config_missing_test.json";
  writeSampleConfigFile(missingTestConfigPath, missingTestConfig.dump(2));
  const QString missingTestOut = dir + "/missing_test_package_out";
  auto missingTestTrain = runNNCLI({"--model", missingTestConfigPath, "--mode", "train", "--device", "cpu", "--output",
                                    missingTestOut, "--log-level", "quiet"});
  CHECK(missingTestTrain.exitCode == 0,
        "missing-test package train exit 0; stderr: " + missingTestTrain.stdErr.toStdString());
  const QString missingTestPackage = findTrainedModel(missingTestOut);
  CHECK(!missingTestPackage.isEmpty(), "package with missing test.samples exists");

  if (missingTestPackage.isEmpty())
    return;

  auto missingTestResult =
    runNNCLI({"--model-package", missingTestPackage, "--mode", "test", "--device", "cpu", "--log-level", "quiet"});
  CHECK(missingTestResult.exitCode == 1, "missing config test manifest exits 1");
  CHECK(missingTestResult.stdErr.contains("Failed to open samples file"),
        "missing config test manifest gives a clear open error");
}

//===================================================================================================================//

static void testConfigSamplesIdxCoexistence()
{
  TestScope _t("testConfigSamplesIdxCoexistence");

  const QString dir = tempDir() + "/config_samples_idx_coexistence";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString configTrainPath = dir + "/config_train_data.json";
  const QString configTestPath = dir + "/config_test_data.json";
  writeManifestFile(configTrainPath, 8, 4);
  writeManifestFile(configTestPath, 2, 4);

  auto config = makeValidationTestAnnConfig(1);
  config["layers"][0]["numNeurons"] = 4;
  config["train"]["samples"] = "config_train_data.json";
  config["test"]["samples"] = "config_test_data.json";
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  QString idxImages;
  QString idxLabels;
  writeTinyIdxFiles(dir + "/idx", 4, idxImages, idxLabels);

  // --samples + --idx-data conflict behavior is unchanged even with a config fallback present.
  auto conflict =
    runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--samples", configTrainPath, "--idx-data",
              idxImages, "--idx-labels", idxLabels, "--output", dir + "/out_conflict", "--log-level", "quiet"});
  CHECK(conflict.exitCode == 1, "--samples + --idx-data still exits 1 with config train.samples present");
  CHECK(conflict.stdErr.contains("Cannot use both --samples and --idx-data"),
        "--samples + --idx-data conflict message unchanged");

  // --idx-data/--idx-labels override config train.samples.
  const QString trainOut = dir + "/out_idx_train";
  auto trainIdx = runNNCLI({"--model", configPath, "--mode", "train", "--device", "cpu", "--idx-data", idxImages,
                            "--idx-labels", idxLabels, "--output", trainOut, "--log-level", "quiet"});
  CHECK(trainIdx.exitCode == 0, "train with IDX exit 0; stderr: " + trainIdx.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(trainOut, modelPath);
  CHECK(md.value("numSamples").toInt() == 4, "train --idx-data overrides config train.samples");

  if (modelPath.isEmpty())
    return;

  // --idx-data/--idx-labels override config test.samples.
  const QString testOut = dir + "/out_idx_test";
  auto testIdx = runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--idx-data", idxImages,
                           "--idx-labels", idxLabels, "--output", testOut, "--log-level", "quiet"});
  CHECK(testIdx.exitCode == 0, "test with IDX exit 0; stderr: " + testIdx.stdErr.toStdString());
  CHECK(readTestOutputNumSamples(testOut + "/test_tiny-images.json") == 4,
        "test --idx-data overrides config test.samples");
}

//===================================================================================================================//

static void testConfigSamplesCnnFallback()
{
  TestScope _t("testConfigSamplesCnnFallback");

  const QString dir = tempDir() + "/config_samples_cnn_fallback";
  QDir(dir).removeRecursively();
  QDir().mkpath(dir);
  const QString manifestDir = dir + "/manifests";
  writeManifestFile(manifestDir + "/train_data.json", 4, 16);
  writeManifestFile(manifestDir + "/eval_data.json", 3, 16);

  auto config = makeValidationTestCnnConfig(1);
  config["train"]["samples"] = "manifests/train_data.json";
  config["test"]["samples"] = "manifests/eval_data.json";
  const QString configPath = dir + "/config.json";
  writeSampleConfigFile(configPath, config.dump(2));

  const QString trainOut = dir + "/train_out";
  auto trainResult = runNNCLI(
    {"--model", configPath, "--mode", "train", "--device", "cpu", "--output", trainOut, "--log-level", "quiet"});
  CHECK(trainResult.exitCode == 0, "CNN config-only train exit 0; stderr: " + trainResult.stdErr.toStdString());

  QString modelPath;
  QJsonObject md = readTrainMetadata(trainOut, modelPath);
  CHECK(md.value("numSamples").toInt() == 4, "CNN train.samples fallback loads the config manifest");

  if (modelPath.isEmpty())
    return;

  const QString testOut = dir + "/test_out";
  auto testResult = runNNCLI(
    {"--model-package", modelPath, "--mode", "test", "--device", "cpu", "--output", testOut, "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "CNN config-only test exit 0; stderr: " + testResult.stdErr.toStdString());
  CHECK(readTestOutputNumSamples(testOut + "/test_eval_data.json") == 3,
        "CNN test.samples fallback tests the config manifest");
}

void runValidationTests()
{
  testAutoValSizeThresholds();
  testStratifiedSplitBasic();
  testStratifiedSplitPreservesClassDistribution();
  testStratifiedSplitDeterministic();
  testStratifiedSplitEdgeCases();
  testValidationConfigParsing();
  testValidationConfigDefaults();
  testConfigSamplePathsResolveRelative();
  testConfigSamplePathsAbsoluteUnchanged();
  testConfigSamplePathsAbsentDefaults();
  testConfigSamplePathsFromConfigFile();
  testExistingFixtureWithoutSampleFields();
  testTestSamplesPackageRoundTrip();
  testExternalValidationOverridesDisabledAndNoSplit();
  testExternalValidationConfigAndCliPrecedence();
  testExternalValidationDrivesMonitorAndBestModel();
  testExternalValidationEarlyStopping();
  testExternalValidationWithAugmentation();
  testInternalValidationStillUsesSplit();
  testExternalValidationCNNRunner();
  testExternalValidationErrors();
  testConfigSamplesTrainFallbackAndOutputNaming();
  testConfigSamplesTestFallbackAndOutputNaming();
  testConfigSamplesCliOverrides();
  testConfigSamplesAbsolutePaths();
  testConfigSamplesMissingErrors();
  testConfigSamplesIdxCoexistence();
  testConfigSamplesCnnFallback();
}
