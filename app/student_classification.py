"""
Clasificación de rendimiento de estudiantes (OVR Lasso) ejecutable en Docker (Spark local + MLflow).

Lectura del dataset local `student-mat.csv` (en el mismo directorio) y registro del experimento en MLflow.
"""

import os
import tempfile
import json
import numpy as np
import pandas as pd

import pyspark.sql.functions as F
from pyspark.sql import SparkSession
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    DecisionTreeClassifier,
    NaiveBayes,
    OneVsRest,
)

import mlflow


def get_spark():
    return (
        SparkSession.builder
        .appName("Students_OVR_Lasso_Local")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
        .getOrCreate()
    )


def load_data(spark):
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "student-mat.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encontró el archivo CSV en: {csv_path}")

    df = spark.read.csv(csv_path, header=True, inferSchema=True, sep=";")
    print(f"Total de registros: {df.count()}")
    df.printSchema()
    return df


def preprocess(df):
    # Mapping categórico -> numérico
    dfp = df
    dfp = dfp.withColumn("school_num", F.when(F.col("school") == "GP", 1).otherwise(0))
    dfp = dfp.withColumn("sex_num", F.when(F.col("sex") == "M", 1).otherwise(0))
    dfp = dfp.withColumn("address_num", F.when(F.col("address") == "U", 1).otherwise(0))
    dfp = dfp.withColumn("famsize_num", F.when(F.col("famsize") == "GT3", 1).otherwise(0))
    dfp = dfp.withColumn("Pstatus_num", F.when(F.col("Pstatus") == "A", 1).otherwise(0))

    binary_cols = [
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    for c in binary_cols:
        dfp = dfp.withColumn(f"{c}_num", F.when(F.col(c) == "yes", 1).otherwise(0))

    # Categoría de rendimiento desde G3
    dfp = dfp.withColumn(
        "PerformanceCategory",
        F.when(F.col("G3") < 10, "LOW")
        .when((F.col("G3") >= 10) & (F.col("G3") < 14), "MEDIUM")
        .when((F.col("G3") >= 14) & (F.col("G3") < 17), "HIGH")
        .otherwise("EXCELLENT"),
    )

    feature_cols = [
        "school_num",
        "sex_num",
        "age",
        "address_num",
        "famsize_num",
        "Pstatus_num",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "schoolsup_num",
        "famsup_num",
        "paid_num",
        "activities_num",
        "nursery_num",
        "higher_num",
        "internet_num",
        "romantic_num",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
    ]

    df_model = dfp.select(*feature_cols, "PerformanceCategory").na.drop()

    # VectorAssembler para features
    casted = [F.col(c).cast("double").alias(c) for c in feature_cols]
    df_cast = df_model.select(*casted, "PerformanceCategory")
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    df_vec = assembler.transform(df_cast)

    # Label: LOW=0, MEDIUM=1, HIGH=2, EXCELLENT=3
    label_col = (
        F.when(F.col("PerformanceCategory") == "LOW", F.lit(0.0))
        .when(F.col("PerformanceCategory") == "MEDIUM", F.lit(1.0))
        .when(F.col("PerformanceCategory") == "HIGH", F.lit(2.0))
        .otherwise(F.lit(3.0))
    )
    df_vec = df_vec.withColumn("label", label_col)

    return df_vec.select("features", "label"), feature_cols


class_names = ["LOW", "MEDIUM", "HIGH", "EXCELLENT"]


def fit_ovr_lasso(df_train, reg_param):
    models = {}
    for idx, name in enumerate(class_names):
        y_col = (
            F.when(F.col("label") == float(idx), F.lit(1.0)).otherwise(F.lit(0.0)).alias("y")
        )
        train_y = df_train.select("features", y_col)
        lr = LinearRegression(
            featuresCol="features",
            labelCol="y",
            elasticNetParam=1.0,
            regParam=reg_param,
            maxIter=200,
            standardization=True,
        )
        models[name] = lr.fit(train_y)
    return models


def add_scores(df_in, models):
    out = df_in
    for name, m in models.items():
        out = m.transform(out).withColumnRenamed("prediction", f"score_{name}")
        for col_drop in ["y", "prediction"]:
            if col_drop in out.columns:
                out = out.drop(col_drop)
    return out


def predict_class(df_in):
    score_cols = [f"score_{n}" for n in class_names]
    pred_idx = F.array_max(F.array(*[F.col(c) for c in score_cols]))
    return (
        df_in.withColumn("pred_idx", pred_idx)
        .withColumn(
            "prediction",
            F.when(F.col("pred_idx") == F.col("score_LOW"), F.lit(0.0))
            .when(F.col("pred_idx") == F.col("score_MEDIUM"), F.lit(1.0))
            .when(F.col("pred_idx") == F.col("score_HIGH"), F.lit(2.0))
            .otherwise(F.lit(3.0)),
        )
        .drop("pred_idx")
    )


def main():
    # MLflow local (montado en /mlruns en el contenedor)
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    mlflow.set_tracking_uri("file:///mlruns")
    mlflow.set_registry_uri("file:///mlruns")
    mlflow.set_experiment("students_ovr_lasso_local")

    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    df = load_data(spark)
    df_vec, feature_cols = preprocess(df)

    train, test = df_vec.randomSplit([0.8, 0.2], seed=42)
    n_all, n_train, n_test = df_vec.count(), train.count(), test.count()
    print(f"Registros: total={n_all}, train={n_train}, test={n_test}")

    reg_grid = [1e-3, 1e-2, 1e-1]
    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    with mlflow.start_run(run_name="OVR_Lasso_Search_and_Final"):
        mlflow.log_param("model_family", "OVR_Lasso_SparkML")
        mlflow.log_param("reg_grid", json.dumps(reg_grid))
        mlflow.log_param("features_count", len(feature_cols))
        mlflow.log_param("train_count", n_train)
        mlflow.log_param("test_count", n_test)

        # Grid search simple usando train como validación rápida
        best_r, best_f1 = None, -1.0
        search_results = []
        for r in reg_grid:
            models_r = fit_ovr_lasso(train, r)
            val_scores = add_scores(train, models_r)
            val_pred = predict_class(val_scores)
            f1_r = evaluator.evaluate(val_pred)
            search_results.append((r, float(f1_r)))
            mlflow.log_metric(f"train_f1_reg_{r}", float(f1_r))
            if f1_r > best_f1:
                best_f1, best_r = float(f1_r), r

        mlflow.log_param("best_reg", best_r)
        mlflow.log_metric("best_train_f1", best_f1)

        # Entrenar final con mejor regParam
        best_models = fit_ovr_lasso(train, best_r)
        test_scored = add_scores(test, best_models)
        test_pred = predict_class(test_scored)

        # Métricas en test
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(test_pred)
        f1 = MulticlassClassificationEvaluator(metricName="f1", labelCol="label", predictionCol="prediction").evaluate(test_pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(test_pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(test_pred)

        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))

        # Importancia de features (suma de |coef|)
        coef_sum_abs = np.zeros(len(feature_cols), dtype=float)
        for name in class_names:
            coef_sum_abs += np.abs(best_models[name].coefficients.toArray())
        ranking = sorted([(f, float(w)) for f, w in zip(feature_cols, coef_sum_abs)], key=lambda x: x[1], reverse=True)

        # Artefactos: guardar ranking e incluso los modelos de SparkML
        with tempfile.TemporaryDirectory() as td:
            # Ranking a CSV
            rank_df = pd.DataFrame(ranking, columns=["feature", "importance"])
            rank_csv = os.path.join(td, "feature_importance.csv")
            rank_df.to_csv(rank_csv, index=False)

            # Matriz de confusión a CSV
            cm = (
                test_pred.groupBy("label", "prediction").count().orderBy("label", "prediction")
            )
            cm_pdf = cm.toPandas().pivot(index="label", columns="prediction", values="count").fillna(0)
            cm_csv = os.path.join(td, "confusion_matrix.csv")
            cm_pdf.to_csv(cm_csv)

            # Guardar modelos SparkML (uno por clase)
            models_dir = os.path.join(td, "ovr_lasso_models")
            os.makedirs(models_dir, exist_ok=True)
            for name in class_names:
                best_models[name].save(os.path.join(models_dir, name))

            mlflow.log_artifacts(td, artifact_path="artifacts")

        print("\n" + "=" * 60)
        print("RESULTADOS EN TEST SET")
        print("=" * 60)
        print(f"Accuracy:           {acc:.4f}")
        print(f"F1 Score:           {f1:.4f}")
        print(f"Weighted Precision: {wp:.4f}")
        print(f"Weighted Recall:    {wr:.4f}")
        print("=" * 60)

    # ============================================================
    # Modelos adicionales para contraste y registro en MLflow
    # ============================================================
    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

    def log_confusion_matrix(df_pred, run_dir_prefix: str, run_name: str):
        cm = df_pred.groupBy("label", "prediction").count().orderBy("label", "prediction")
        cm_pdf = cm.toPandas().pivot(index="label", columns="prediction", values="count").fillna(0)
        with tempfile.TemporaryDirectory() as td:
            cm_csv = os.path.join(td, f"{run_dir_prefix}_confusion_matrix.csv")
            cm_pdf.to_csv(cm_csv)
            mlflow.log_artifact(cm_csv, artifact_path="artifacts")

    # 1) Logistic Regression multinomial
    with mlflow.start_run(run_name="LogisticRegression_Multinomial", nested=False):
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=200)
        lr_model = lr.fit(train)
        pred = lr_model.transform(test)
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(pred)
        f1 = evaluator.evaluate(pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(pred)
        mlflow.log_param("model", "LogisticRegression_Multinomial")
        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))
        # Coeficientes
        with tempfile.TemporaryDirectory() as td:
            coefs = lr_model.coefficientMatrix.toArray()
            coef_csv = os.path.join(td, "coefficients.csv")
            pd.DataFrame(coefs).to_csv(coef_csv, index=False)
            mlflow.log_artifact(coef_csv, artifact_path="artifacts")
        log_confusion_matrix(pred, "lr_multinomial", "LogReg")
        print("\n[LogReg Multinomial] Accuracy={:.4f} F1={:.4f} WP={:.4f} WR={:.4f}".format(acc, f1, wp, wr))

    # 2) OneVsRest con LogisticRegression base
    with mlflow.start_run(run_name="OneVsRest_LogisticRegression", nested=False):
        base_lr = LogisticRegression(maxIter=200, regParam=0.0, elasticNetParam=0.0, featuresCol="features", labelCol="label")
        ovr = OneVsRest(classifier=base_lr, featuresCol="features", labelCol="label")
        ovr_model = ovr.fit(train)
        pred = ovr_model.transform(test)
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(pred)
        f1 = evaluator.evaluate(pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(pred)
        mlflow.log_param("model", "OneVsRest_LogisticRegression")
        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))
        log_confusion_matrix(pred, "ovr_logreg", "OVR_LogReg")
        print("\n[OVR LogReg] Accuracy={:.4f} F1={:.4f} WP={:.4f} WR={:.4f}".format(acc, f1, wp, wr))

    # 3) RandomForestClassifier
    with mlflow.start_run(run_name="RandomForestClassifier", nested=False):
        rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=6, seed=42)
        rf_model = rf.fit(train)
        pred = rf_model.transform(test)
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(pred)
        f1 = evaluator.evaluate(pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(pred)
        mlflow.log_param("model", "RandomForestClassifier")
        mlflow.log_param("numTrees", 50)
        mlflow.log_param("maxDepth", 6)
        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))
        # Importancias
        with tempfile.TemporaryDirectory() as td:
            importances = rf_model.featureImportances.toArray()
            imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
            imp_df = imp_df.sort_values("importance", ascending=False)
            imp_csv = os.path.join(td, "feature_importances_rf.csv")
            imp_df.to_csv(imp_csv, index=False)
            mlflow.log_artifact(imp_csv, artifact_path="artifacts")
        log_confusion_matrix(pred, "rf", "RF")
        print("\n[RandomForest] Accuracy={:.4f} F1={:.4f} WP={:.4f} WR={:.4f}".format(acc, f1, wp, wr))

    # 4) DecisionTreeClassifier
    with mlflow.start_run(run_name="DecisionTreeClassifier", nested=False):
        dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", maxDepth=6, seed=42)
        dt_model = dt.fit(train)
        pred = dt_model.transform(test)
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(pred)
        f1 = evaluator.evaluate(pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(pred)
        mlflow.log_param("model", "DecisionTreeClassifier")
        mlflow.log_param("maxDepth", 6)
        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))
        # Importancias
        with tempfile.TemporaryDirectory() as td:
            importances = dt_model.featureImportances.toArray()
            imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances})
            imp_df = imp_df.sort_values("importance", ascending=False)
            imp_csv = os.path.join(td, "feature_importances_dt.csv")
            imp_df.to_csv(imp_csv, index=False)
            mlflow.log_artifact(imp_csv, artifact_path="artifacts")
        log_confusion_matrix(pred, "dt", "DT")
        print("\n[DecisionTree] Accuracy={:.4f} F1={:.4f} WP={:.4f} WR={:.4f}".format(acc, f1, wp, wr))

    # 5) NaiveBayes (requiere features no negativas; estas lo son)
    with mlflow.start_run(run_name="NaiveBayes", nested=False):
        nb = NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)
        nb_model = nb.fit(train)
        pred = nb_model.transform(test)
        acc = MulticlassClassificationEvaluator(metricName="accuracy", labelCol="label", predictionCol="prediction").evaluate(pred)
        f1 = evaluator.evaluate(pred)
        wp = MulticlassClassificationEvaluator(metricName="weightedPrecision", labelCol="label", predictionCol="prediction").evaluate(pred)
        wr = MulticlassClassificationEvaluator(metricName="weightedRecall", labelCol="label", predictionCol="prediction").evaluate(pred)
        mlflow.log_param("model", "NaiveBayes")
        mlflow.log_metric("test_accuracy", float(acc))
        mlflow.log_metric("test_f1", float(f1))
        mlflow.log_metric("test_weighted_precision", float(wp))
        mlflow.log_metric("test_weighted_recall", float(wr))
        log_confusion_matrix(pred, "nb", "NB")
        print("\n[NaiveBayes] Accuracy={:.4f} F1={:.4f} WP={:.4f} WR={:.4f}".format(acc, f1, wp, wr))

    spark.stop()
    print("\n✅ Runs registrados en MLflow. Abre http://localhost:5252 y revisa el experimento 'students_ovr_lasso_local'.")


if __name__ == "__main__":
    main()