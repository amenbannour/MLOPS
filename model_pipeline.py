"""Pipeline XGBoost de réadmission hospitalière à 30 jours, avec MLflow.

Conserve les fonctions utilisées par les ateliers précédents.
"""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SELECTED_FEATURES = [
    "age",
    "gender",
    "race",
    "admission_type_id",
    "admission_source_id",
    "time_in_hospital",
    "medical_specialty",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    "max_glu_serum",
    "A1Cresult",
    "insulin",
    "metformin",
    "glipizide",
    "glyburide",
    "change",
    "diabetesMed",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
]


def prepare_data(csv_path):
    """Charger le CSV, créer la cible et préparer les données (80/20)."""
    df = pd.read_csv(csv_path)
    required = SELECTED_FEATURES + ["readmitted"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {csv_path}: {missing}")

    X = df[SELECTED_FEATURES].copy()
    y = (df["readmitted"] == "<30").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Prend en charge les types texte récents de pandas 3.
    categorical_features = X.select_dtypes(include=["object", "str"]).columns.tolist()
    numeric_features = X.columns.difference(categorical_features, sort=False).tolist()
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)
    return X_train_encoded, X_test_encoded, y_train, y_test, preprocessor


def train_model(X_train, y_train):
    """Entraîner le XGBoost final retenu dans le notebook."""
    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    if positives == 0:
        raise ValueError("Aucune réadmission positive dans les données d'entraînement")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=negatives / positives,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Calculer les métriques et la matrice de confusion."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def save_model(model, preprocessor, output_dir="artifacts"):
    """Sauvegarder le modèle XGBoost et le préprocesseur."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "xgb_readmission_model.json"
    preprocessor_path = directory / "preprocessor.pkl"
    model.save_model(str(model_path))
    joblib.dump(preprocessor, preprocessor_path)
    return model_path, preprocessor_path


def load_model(output_dir="artifacts"):
    """Recharger les artefacts du pipeline depuis une source fiable."""
    directory = Path(output_dir)
    model = XGBClassifier()
    model.load_model(str(directory / "xgb_readmission_model.json"))
    preprocessor = joblib.load(directory / "preprocessor.pkl")
    return model, preprocessor


def log_mlflow_experiment(model, preprocessor, metrics, output_dir="artifacts"):
    """Enregistrer paramètres, métriques, modèle et fichiers dans une même run.

    MLflow doit être lancé sur http://127.0.0.1:5000.
    """
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Hospital_Readmission_XGBoost")

    with mlflow.start_run(run_name="xgboost_prefect") as run:
        params = model.get_params()
        tracked_keys = [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "scale_pos_weight",
            "objective",
            "eval_metric",
            "random_state",
        ]
        mlflow.log_params({key: params[key] for key in tracked_keys})
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("n_features_original", len(SELECTED_FEATURES))

        mlflow.log_metrics(
            {key: value for key, value in metrics.items() if key != "confusion_matrix"}
        )

        paths = save_model(model, preprocessor, output_dir)
        for path in paths:
            mlflow.log_artifact(str(path), artifact_path="saved_files")

        # La matrice de confusion n'est pas une métrique scalaire.
        mlflow.log_dict(
            {"confusion_matrix": metrics["confusion_matrix"]},
            "evaluation/confusion_matrix.json",
        )

        # XGBClassifier est un modèle XGBoost : utiliser le flavor dédié.
        mlflow.xgboost.log_model(model, name="xgboost_readmission")
        return run.info.run_id
