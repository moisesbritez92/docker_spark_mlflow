from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import mlflow

mlflow.set_tracking_uri("file:///mlruns")
mlflow.set_experiment("spark-ml-docker")

spark = (SparkSession.builder
         .appName("local-mllib-docker")
         .master("local[*]")
         .getOrCreate())


# Dataset simple
data = spark.createDataFrame([
    (0.5, 1.0, 0.3, 10.0),
    (1.5, -0.2, 0.1, 12.0),
    (0.2, 0.4, 0.8, 8.0),
    (2.0, 0.1, 0.2, 15.0),
], ["x1", "x2", "x3", "label"])

va = VectorAssembler(inputCols=["x1", "x2", "x3"], outputCol="features")
df = va.transform(data)

train, test = df.randomSplit([0.8, 0.2], seed=42)

with mlflow.start_run(run_name="RF_local_docker"):
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="label",
        numTrees=50,
        maxDepth=6,
        seed=42
    )
    model = rf.fit(train)
    preds = model.transform(test)

    evaluator = RegressionEvaluator(labelCol="label", predictionCol="prediction")
    rmse = evaluator.evaluate(preds, {evaluator.metricName: "rmse"})
    r2 = evaluator.evaluate(preds, {evaluator.metricName: "r2"})

    mlflow.log_param("numTrees", 50)
    mlflow.log_param("maxDepth", 6)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    mlflow.spark.log_model(model, artifact_path="model")

    print(f"✅ Entrenado. RMSE={rmse:.4f} | R2={r2:.4f}")

spark.stop()
