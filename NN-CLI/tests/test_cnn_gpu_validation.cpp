#include "test_helpers.hpp"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <cmath>

//===================================================================================================================//

// Regression guard for nn-y0k: the CNN GPU validation core must receive the trained dense-head
// parameters. CNN::GPUBufferManager::syncParametersToGPU synced the conv/norm/residual weights
// but uploaded the ANN worker's stale dense parameters, so epoch validation metrics came from an
// untrained dense head and disagreed with test/predict on the saved checkpoint. This test trains
// briefly with external validation on GPU and asserts the final epoch's confusion matrix,
// per-class recalls, accuracy and loss match `--mode test` of the saved package on the same
// manifest. GPU-gated.
static void testCNNGPUValidationMatchesCheckpointTest()
{
  TestScope _t("testCNNGPUValidationMatchesCheckpointTest");

  if (!checkGPUAvailable()) {
    std::cout << "(skipped — no GPU available)" << std::endl;
    return;
  }

  const QString samplesPath = fixturePath("cnn_validation_samples.json");
  const QString outDir = tempDir() + "/cnn_gpu_validation_out";
  QDir(outDir).removeRecursively();
  QDir().mkpath(outDir);

  auto trainResult =
    runNNCLI({"--model", fixturePath("cnn_validation_config.json"), "--mode", "train", "--device", "gpu", "--samples",
              samplesPath, "--val-samples", samplesPath, "--output", outDir, "--log-level", "quiet"},
             120000);
  CHECK(trainResult.exitCode == 0,
        "CNN GPU validation: training exit code 0; stderr: " + trainResult.stdErr.toStdString());

  QString modelPath = findTrainedModel(outDir);
  CHECK(!modelPath.isEmpty(), "CNN GPU validation: trained model file exists");

  if (trainResult.exitCode != 0 || modelPath.isEmpty()) {
    std::cout << "(training failed, skipping validation comparison)" << std::endl;
    return;
  }

  const QJsonObject root = readModelJsonFromPackage(modelPath);
  CHECK(!root.isEmpty(), "CNN GPU validation: model.json readable");

  QJsonObject lastValRecord;
  const QJsonArray epochs = root.value("trainMetadata").toObject().value("epochs").toArray();

  for (const QJsonValue& epochValue : epochs) {
    const QJsonObject record = epochValue.toObject();

    if (record.value("hasValLoss").toBool(false) && record.contains("valConfusionMatrix"))
      lastValRecord = record;
  }

  CHECK(!lastValRecord.isEmpty(), "CNN GPU validation: epoch record with validation confusion matrix exists");

  if (lastValRecord.isEmpty())
    return;

  const QJsonObject valMatrix = lastValRecord.value("valConfusionMatrix").toObject();
  const double valLoss = lastValRecord.value("valLoss").toDouble();
  const double valAccuracy = valMatrix.value("accuracy").toDouble();
  const QJsonArray valMatrixValues = valMatrix.value("matrix").toArray();
  const QJsonArray valPerClass = valMatrix.value("perClass").toArray();

  const QString testOutDir = tempDir() + "/cnn_gpu_validation_test";
  QDir(testOutDir).removeRecursively();

  auto testResult = runNNCLI({"--model-package", modelPath, "--mode", "test", "--device", "gpu", "--samples",
                              samplesPath, "--output", testOutDir, "--log-level", "quiet"});
  CHECK(testResult.exitCode == 0, "CNN GPU validation: test exit code 0; stderr: " + testResult.stdErr.toStdString());

  const QString testJsonPath = QDir(testOutDir).filePath("test_" + QFileInfo(samplesPath).completeBaseName() + ".json");
  QFile testFile(testJsonPath);
  CHECK(testFile.open(QIODevice::ReadOnly), "CNN GPU validation: test output JSON readable");

  if (!testFile.isOpen())
    return;

  const QJsonObject testRoot = QJsonDocument::fromJson(testFile.readAll()).object();
  testFile.close();

  const QJsonObject testMetrics = testRoot.value("metrics").toObject();
  const QJsonObject testMatrix = testRoot.value("confusionMatrix").toObject();
  const double testLoss = testMetrics.value("averageLoss").toDouble();
  const double testAccuracy = testMatrix.value("accuracy").toDouble();
  const QJsonArray testMatrixValues = testMatrix.value("matrix").toArray();
  const QJsonArray testPerClass = testMatrix.value("perClass").toArray();

  CHECK(valMatrixValues.size() == testMatrixValues.size() && !valMatrixValues.isEmpty(),
        "CNN GPU validation: confusion matrices are non-empty and have the same size");

  bool matricesMatch = valMatrixValues.size() == testMatrixValues.size() && !valMatrixValues.isEmpty();

  for (int i = 0; matricesMatch && i < valMatrixValues.size(); i++) {
    matricesMatch = valMatrixValues.at(i).toInt() == testMatrixValues.at(i).toInt();
  }

  CHECK(matricesMatch,
        "CNN GPU validation: final epoch validation confusion matrix matches checkpoint test on the same manifest");

  CHECK(valPerClass.size() == testPerClass.size() && !valPerClass.isEmpty(),
        "CNN GPU validation: per-class metrics are non-empty and have the same size");

  bool recallsMatch = valPerClass.size() == testPerClass.size() && !valPerClass.isEmpty();

  for (int i = 0; recallsMatch && i < valPerClass.size(); i++) {
    const double valRecall = valPerClass.at(i).toObject().value("recall").toDouble();
    const double testRecall = testPerClass.at(i).toObject().value("recall").toDouble();
    recallsMatch = std::fabs(valRecall - testRecall) < 1e-5;
  }

  CHECK(recallsMatch, "CNN GPU validation: final epoch validation per-class recalls match checkpoint test");

  CHECK_NEAR(valAccuracy, testAccuracy, 1e-4,
             "CNN GPU validation: final epoch validation accuracy matches checkpoint test");
  CHECK_NEAR(valLoss, testLoss, 1e-4, "CNN GPU validation: final epoch validation loss matches checkpoint test");

  std::cout << "(valLoss " << valLoss << " testLoss " << testLoss << ", valAcc " << valAccuracy << " testAcc "
            << testAccuracy << ")" << std::endl;
}

//===================================================================================================================//

void runCNNGPUValidationTests()
{
  testCNNGPUValidationMatchesCheckpointTest();
}
