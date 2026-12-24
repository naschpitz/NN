#ifndef NN_CLI_RUNNERUTILS_HPP
#define NN_CLI_RUNNERUTILS_HPP

#include "Common/Common_TestResult.hpp"
#include "NN-CLI_AugmentationConfig.hpp"
#include "NN-CLI_DataType.hpp"
#include "NN-CLI_ImageLoader.hpp"
#include "NN-CLI_IOConfig.hpp"
#include "NN-CLI_LogLevel.hpp"
#include "NN-CLI_ModelSerializer.hpp"
#include "NN-CLI_Utils.hpp"

#include <QCommandLineParser>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <json.hpp>

#include <iostream>
#include <string>
#include <utility>
#include <vector>

//===================================================================================================================//

namespace NN_CLI
{

  //===================================================================================================================//
  //-- RunnerUtils class --//
  //===================================================================================================================//

  class RunnerUtils
  {
    public:
      //-- finishTrainCommon --//
      template <typename CoreT, typename SaveFn>
      static int finishTrainCommon(LogLevel logLevel, const QCommandLineParser& parser, const QString& inputFilePath,
                                   const CoreT& core, const SaveFn& saveFn);

      //-- resolvePredictOutputPath --//
      static QString resolvePredictOutputPath(const QCommandLineParser& parser, const IOConfig& ioConfig);

      //-- resolveTestOutputPath --//
      static QString resolveTestOutputPath(const QCommandLineParser& parser, const QString& samplesPath);

      //-- resolveExternalValidationPath --//
      static std::string resolveExternalValidationPath(const QCommandLineParser& parser,
                                                       const AugmentationConfig& augConfig);

      //-- resolveConfigSampleFallback --//
      static std::string resolveConfigSampleFallback(const QCommandLineParser& parser,
                                                     const std::string& configSamples);

      //-- resolveOutputDir --//
      static QString resolveOutputDir(const QCommandLineParser& parser, const QString& fallbackDir);

      //-- writePredictOutput --//
      template <typename ResultsT>
      static int writePredictOutput(const ResultsT& results, const QString& outputPath, const IOConfig& ioConfig,
                                    LogLevel logLevel, const std::string& startTimeStr, const std::string& endTimeStr,
                                    double durationSeconds, const std::string& durationFormatted, size_t numInputs);

      //-- writeTestOutput --//
      template <typename T>
      static int writeTestOutput(const Common::TestResult<T>& result, const QString& outputPath, LogLevel logLevel,
                                 const std::string& startTimeStr, const std::string& endTimeStr, double durationSeconds,
                                 const std::string& durationFormatted);

      //-- loadSamplesFromOptionsCommon --//
      template <typename SamplesT, typename LoadJsonFn, typename LoadIdxFn>
      static std::pair<SamplesT, bool>
      loadSamplesFromOptionsCommon(const QCommandLineParser& parser, LogLevel logLevel, const IOConfig& ioConfig,
                                   const std::string& modeName, QString& inputFilePath, LoadJsonFn&& loadJsonSamples,
                                   LoadIdxFn&& loadIdxSamples);
  };

} // namespace NN_CLI

//===================================================================================================================//
//  Template method implementations — must be in header for instantiation
//===================================================================================================================//

namespace NN_CLI
{

  template <typename CoreT, typename SaveFn>
  int RunnerUtils::finishTrainCommon(LogLevel logLevel, const QCommandLineParser& parser, const QString& inputFilePath,
                                     const CoreT& core, const SaveFn& saveFn)
  {
    if (logLevel > LogLevel::QUIET)
      std::cout << "\nTraining completed.\n";

    const auto& trainConfig = core.getTrainConfig();
    const auto& trainMetadata = core.getTrainMetadata();
    // lastEpoch is a 0-based index, so the count of epochs trained is index + 1.
    // Fall back to the configured numEpochs when no epoch completed.
    ulong actualEpochs =
      trainMetadata.epochHistory.empty() ? trainConfig.numEpochs : trainMetadata.epochHistory.back().epoch + 1;

    QString outputDir = resolveOutputDir(parser, QFileInfo(inputFilePath).absoluteDir().filePath("output"));

    std::string outputPathStr = ModelSerializer::generateDefaultOutputPath(
      outputDir, actualEpochs, trainMetadata.numSamples, trainMetadata.finalLoss);

    saveFn(outputPathStr);

    if (logLevel > LogLevel::QUIET)
      std::cout << "Model saved to: " << outputPathStr << "\n";
    return 0;
  }

  //===================================================================================================================//

  inline QString RunnerUtils::resolvePredictOutputPath(const QCommandLineParser& parser, const IOConfig& ioConfig)
  {
    QString inputPath = parser.value("input");
    QFileInfo inputInfo(inputPath);

    QString outputDir = resolveOutputDir(parser, inputInfo.absoluteDir().filePath("output"));

    if (ioConfig.outputType == DataType::IMAGE) {
      return QDir(outputDir).filePath("predict_" + inputInfo.completeBaseName());
    }

    return QDir(outputDir).filePath("predict_" + inputInfo.completeBaseName() + ".json");
  }

  //===================================================================================================================//

  inline QString RunnerUtils::resolveTestOutputPath(const QCommandLineParser& parser, const QString& samplesPath)
  {
    QFileInfo samplesInfo(samplesPath);
    QString outputDir = resolveOutputDir(parser, samplesInfo.absoluteDir().filePath("output"));
    return QDir(outputDir).filePath("test_" + samplesInfo.completeBaseName() + ".json");
  }

  //===================================================================================================================//

  // CLI --val-samples wins over the config's train.validation.samples.
  inline std::string RunnerUtils::resolveExternalValidationPath(const QCommandLineParser& parser,
                                                                const AugmentationConfig& augConfig)
  {
    if (parser.isSet("val-samples"))
      return parser.value("val-samples").toStdString();

    return augConfig.validationConfig.samples;
  }

  //===================================================================================================================//

  // Config sample paths are a fallback only: --samples or IDX options always win (and the
  // normal --samples/--idx-data conflict handling owns those cases).
  inline std::string RunnerUtils::resolveConfigSampleFallback(const QCommandLineParser& parser,
                                                              const std::string& configSamples)
  {
    if (parser.isSet("samples") || parser.isSet("idx-data") || parser.isSet("idx-labels"))
      return {};

    return configSamples;
  }

  //===================================================================================================================//

  inline QString RunnerUtils::resolveOutputDir(const QCommandLineParser& parser, const QString& fallbackDir)
  {
    QString dir = parser.isSet("output") ? parser.value("output") : fallbackDir;
    return Utils<>::ensureOutputDir(QDir(dir).absolutePath());
  }

  //===================================================================================================================//

  template <typename ResultsT>
  int RunnerUtils::writePredictOutput(const ResultsT& results, const QString& outputPath, const IOConfig& ioConfig,
                                      LogLevel logLevel, const std::string& startTimeStr, const std::string& endTimeStr,
                                      double durationSeconds, const std::string& durationFormatted, size_t numInputs)
  {
    // When outputType is IMAGE, save images to a folder
    if (ioConfig.outputType == DataType::IMAGE) {
      if (!ioConfig.hasOutputShape()) {
        std::cerr << "Error: outputType is 'image' but no outputShape provided in config.\n";
        return 1;
      }

      QDir outDir(outputPath);

      if (!outDir.exists())
        QDir().mkpath(outputPath);

      for (size_t i = 0; i < results.size(); ++i) {
        QString imgName = QString::number(i) + ".png";
        std::string imgPath = outDir.filePath(imgName).toStdString();
        ImageLoader::saveImage(imgPath, results[i].output, static_cast<int>(ioConfig.outputC),
                               static_cast<int>(ioConfig.outputH), static_cast<int>(ioConfig.outputW));
      }

      if (logLevel > LogLevel::QUIET) {
        std::cout << "Predict images saved to: " << outputPath.toStdString() << "\n";
        std::cout << "  Images: " << results.size() << "\n";
        std::cout << "  Shape: " << ioConfig.outputC << "x" << ioConfig.outputH << "x" << ioConfig.outputW << "\n";
        std::cout << "  Duration: " << durationFormatted << "\n";
      }

      return 0;
    }

    // Standard vector output: save as JSON.
    // For each input we emit both the post-activation `output` and the pre-activation
    // `logits` of the last layer so callers can compute calibration / OOD scores
    // (max-logit, logit-norm, free-energy) that softmax discards.
    std::vector<std::vector<float>> outputs;
    std::vector<std::vector<float>> logits;
    outputs.reserve(results.size());
    logits.reserve(results.size());

    for (const auto& r : results) {
      outputs.push_back(r.output);
      logits.push_back(r.logits);
    }

    nlohmann::ordered_json resultJson;
    nlohmann::ordered_json predictMetadataJson;
    predictMetadataJson["startTime"] = startTimeStr;
    predictMetadataJson["endTime"] = endTimeStr;
    predictMetadataJson["durationSeconds"] = durationSeconds;
    predictMetadataJson["durationFormatted"] = durationFormatted;
    predictMetadataJson["numInputs"] = numInputs;
    resultJson["predictMetadata"] = predictMetadataJson;
    resultJson["outputs"] = outputs;
    resultJson["logits"] = logits;

    QFile outputFile(outputPath);

    if (!outputFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
      std::cerr << "Error: Failed to open output file: " << outputPath.toStdString() << "\n";
      return 1;
    }

    std::string jsonStr = resultJson.dump(2);
    outputFile.write(jsonStr.c_str(), jsonStr.size());
    outputFile.close();

    if (logLevel > LogLevel::QUIET)
      std::cout << "Predict result saved to: " << outputPath.toStdString() << "\n";
    return 0;
  }

  //===================================================================================================================//

  template <typename T>
  int RunnerUtils::writeTestOutput(const Common::TestResult<T>& result, const QString& outputPath, LogLevel logLevel,
                                   const std::string& startTimeStr, const std::string& endTimeStr,
                                   double durationSeconds, const std::string& durationFormatted)
  {
    nlohmann::ordered_json resultJson;
    nlohmann::ordered_json testMetadataJson;
    testMetadataJson["startTime"] = startTimeStr;
    testMetadataJson["endTime"] = endTimeStr;
    testMetadataJson["durationSeconds"] = durationSeconds;
    testMetadataJson["durationFormatted"] = durationFormatted;
    testMetadataJson["numSamples"] = result.numSamples;
    resultJson["testMetadata"] = testMetadataJson;

    nlohmann::ordered_json metricsJson;
    metricsJson["numSamples"] = result.numSamples;
    metricsJson["totalLoss"] = static_cast<double>(result.totalLoss);
    metricsJson["averageLoss"] = static_cast<double>(result.averageLoss);
    metricsJson["numCorrect"] = result.numCorrect;
    metricsJson["accuracy"] = static_cast<double>(result.accuracy);
    resultJson["metrics"] = metricsJson;

    if (!result.confusionMatrix.empty())
      ModelSerializer::serializeConfusionMatrix(resultJson, "confusionMatrix", result.confusionMatrix);

    QFile outputFile(outputPath);

    if (!outputFile.open(QIODevice::WriteOnly | QIODevice::Text)) {
      std::cerr << "Error: Failed to open output file: " << outputPath.toStdString() << "\n";
      return 1;
    }

    std::string jsonStr = resultJson.dump(2);
    outputFile.write(jsonStr.c_str(), jsonStr.size());
    outputFile.close();

    if (logLevel > LogLevel::QUIET)
      std::cout << "Test results saved to: " << outputPath.toStdString() << "\n";
    return 0;
  }

  //===================================================================================================================//

  template <typename SamplesT, typename LoadJsonFn, typename LoadIdxFn>
  std::pair<SamplesT, bool> RunnerUtils::loadSamplesFromOptionsCommon(
    const QCommandLineParser& parser, LogLevel logLevel, const IOConfig& ioConfig, const std::string& modeName,
    QString& inputFilePath, LoadJsonFn&& loadJsonSamples, LoadIdxFn&& loadIdxSamples)
  {
    SamplesT samples;

    bool hasJsonSamples = parser.isSet("samples");
    bool hasIdxData = parser.isSet("idx-data");
    bool hasIdxLabels = parser.isSet("idx-labels");

    if (Utils<float>::checkSamplesIdxDataConflict(parser))
      return {samples, false};

    ulong displayProgressReports = (logLevel > LogLevel::QUIET) ? ioConfig.progressReports : 0;

    if (hasJsonSamples) {
      QString samplesPath = parser.value("samples");
      inputFilePath = samplesPath;

      if (logLevel >= LogLevel::INFO)
        std::cout << "Loading " << modeName << " samples from JSON: " << samplesPath.toStdString() << "\n";
      samples = loadJsonSamples(samplesPath.toStdString(), displayProgressReports);
    } else if (hasIdxData) {
      if (!hasIdxLabels) {
        std::cerr << "Error: --idx-labels is required when using --idx-data.\n";
        return {samples, false};
      }

      QString idxDataPath = parser.value("idx-data");
      QString idxLabelsPath = parser.value("idx-labels");
      inputFilePath = idxDataPath;

      if (logLevel >= LogLevel::INFO) {
        std::cout << "Loading " << modeName << " samples from IDX:\n";
        std::cout << "  Data:   " << idxDataPath.toStdString() << "\n";
        std::cout << "  Labels: " << idxLabelsPath.toStdString() << "\n";
      }

      samples = loadIdxSamples(idxDataPath.toStdString(), idxLabelsPath.toStdString(), displayProgressReports);
    } else {
      const std::string configField = (modeName == "train") ? "train.samples" : "test.samples";
      std::cerr << "Error: " << modeName << " requires either --samples (JSON) or --idx-data and --idx-labels (IDX), "
                << "or " << configField << " in the config.\n";
      return {samples, false};
    }

    if (logLevel >= LogLevel::INFO)
      std::cout << "Loaded " << samples.size() << " " << modeName << " samples.\n";

    return {samples, true};
  }

} // namespace NN_CLI

#endif // NN_CLI_RUNNERUTILS_HPP
