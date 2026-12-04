"""Ateliers 3, 4 et 5 MLOps : Prefect, FastAPI et MLflow.

Pipeline sans audit de sécurité, conformément à la consigne du TP.
"""

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from prefect import flow, get_run_logger, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    log_mlflow_experiment,
)

ROOT = Path(__file__).resolve().parent

CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


# ============================================================
# 1. FONCTION UTILITAIRE
# ============================================================


def command(*args):
    """Exécuter une commande dans l'environnement Python actif."""
    subprocess.run(list(args), cwd=ROOT, check=True)


# ============================================================
# 2. TASKS : QUALITÉ DU CODE
# ============================================================


@task(name="Installer les dependances", log_prints=True)
def install_dependencies():
    """Installer les bibliothèques du projet."""
    command(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        "requirements.txt",
    )


@task(name="Formatter le code", log_prints=True)
def format_code():
    """Formater les fichiers Python du pipeline."""
    command(
        sys.executable,
        "-m",
        "black",
        *CODE_FILES,
    )


@task(name="Verifier la qualite", log_prints=True)
def quality_code():
    """Vérifier la qualité du code avec Ruff."""
    command(
        sys.executable,
        "-m",
        "ruff",
        "check",
        "--select",
        "E4,E7,E9,F63,F7,F82",
        *CODE_FILES,
    )


@task(name="Executer les tests unitaires", log_prints=True)
def unit_tests():
    """Exécuter les tests unitaires avec Pytest."""
    command(
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "test_pipeline.py",
    )


# ============================================================
# 3. TASKS : MACHINE LEARNING
# ============================================================


@task(name="Preparer les donnees")
def prepare_task(data_path):
    """Préparer les données."""
    return prepare_data(str(ROOT / data_path))


@task(name="Entrainer XGBoost")
def train_task(X_train, y_train):
    """Entraîner le modèle XGBoost."""
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modele")
def save_task(model, preprocessor, output_dir):
    """Sauvegarder le modèle et le préprocesseur."""
    return save_model(
        model,
        preprocessor,
        str(ROOT / output_dir),
    )


@task(name="Charger le modele")
def load_task(output_dir):
    """Charger les artefacts sauvegardés."""
    return load_model(str(ROOT / output_dir))


@task(name="Evaluer le modele")
def evaluate_task(model, X_test, y_test):
    """Calculer les métriques de classification."""
    metrics = evaluate_model(model, X_test, y_test)

    get_run_logger().info(
        "Metriques : %s",
        json.dumps(metrics, ensure_ascii=False),
    )

    return metrics


@task(name="Predire un exemple")
def predict_task(model, X_test):
    """Prédire la réadmission du premier patient du test."""
    prediction = int(model.predict(X_test[:1])[0])
    probability = float(model.predict_proba(X_test[:1])[0, 1])

    get_run_logger().info(
        "Exemple : classe=%s, proba=%.4f",
        prediction,
        probability,
    )

    return {
        "classe": prediction,
        "probabilite": probability,
    }


# ============================================================
# 4. TASK : FASTAPI (ATELIER 4)
# ============================================================


@task(name="Demarrer API FastAPI", log_prints=True)
def start_api_task():
    """Démarrer FastAPI en arrière-plan sur le port 8000."""

    api_file = ROOT / "api_fastapi.py"

    if not api_file.is_file():
        raise FileNotFoundError("Le fichier api_fastapi.py est introuvable.")

    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError(
                "Le port 8000 est déjà utilisé. " "Arrête ton ancien serveur FastAPI."
            )

    with open(ROOT / "uvicorn.log", "a") as logfile:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api_fastapi:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=ROOT,
            stdout=logfile,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    time.sleep(2)

    if process.poll() is not None:
        raise RuntimeError("FastAPI n'a pas démarré. Consulte uvicorn.log.")

    get_run_logger().info(
        "Serveur FastAPI demarre avec PID %s",
        process.pid,
    )

    return {
        "pid": process.pid,
        "url": "http://127.0.0.1:8000/docs",
    }


# ============================================================
# 5. NOUVELLE TASK : MLFLOW (ATELIER 5)
# ============================================================


@task(name="Enregistrer experience MLflow", log_prints=True)
def mlflow_task(model, preprocessor, metrics, output_dir):
    """Enregistrer paramètres, métriques et modèle avec MLflow."""

    run_id = log_mlflow_experiment(
        model,
        preprocessor,
        metrics,
        str(ROOT / output_dir),
    )

    get_run_logger().info(
        "Experience MLflow enregistree : %s",
        run_id,
    )

    return run_id


# ============================================================
# 6. FLOWS PREFECT
# ============================================================


@flow(name="code", log_prints=True)
def code_flow():
    """Installer, formater, vérifier et tester le code."""
    install_dependencies()
    format_code()
    quality_code()
    unit_tests()


@flow(name="train", log_prints=True)
def train_flow(
    data_path="diabetes_cleaned.csv",
    output_dir="artifacts",
):
    """Préparer, entraîner et sauvegarder le modèle."""

    X_train, _, y_train, _, preprocessor = prepare_task(data_path)

    model = train_task(X_train, y_train)

    paths = save_task(
        model,
        preprocessor,
        output_dir,
    )

    return [str(p) for p in paths]


@flow(name="evaluate", log_prints=True)
def evaluate_flow(
    data_path="diabetes_cleaned.csv",
    output_dir="artifacts",
):
    """Charger un modèle existant et l'évaluer."""

    _, X_test, _, y_test, _ = prepare_task(data_path)

    model, _ = load_task(output_dir)

    return evaluate_task(model, X_test, y_test)


@flow(name="all", log_prints=True)
def all_flow(
    data_path="diabetes_cleaned.csv",
    output_dir="artifacts",
):
    """Exécuter le pipeline complet avec suivi MLflow."""

    # Étape 1 : Contrôles de qualité
    code_flow()

    # Étape 2 : Préparation des données
    X_train, X_test, y_train, y_test, preprocessor = prepare_task(data_path)

    # Étape 3 : Entraînement
    model = train_task(X_train, y_train)

    # Étape 4 : Sauvegarde du modèle
    save_task(model, preprocessor, output_dir)

    # Étape 5 : Évaluation
    metrics = evaluate_task(model, X_test, y_test)

    # Étape 6 : Enregistrement dans MLflow
    mlflow_task(model, preprocessor, metrics, output_dir)

    # Étape 7 : Prédiction
    predict_task(model, X_test)

    return metrics


# ============================================================
# 7. FLOW FASTAPI (ATELIER 4)
# ============================================================


@flow(name="api", log_prints=True)
def api_flow():
    """Démarrer FastAPI depuis Prefect."""
    return start_api_task()


# ============================================================
# 8. MENU PRINCIPAL
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Ateliers 3, 4 et 5 : Prefect, FastAPI et MLflow"
    )

    parser.add_argument(
        "--flow",
        required=True,
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "api",
        ],
    )

    parser.add_argument(
        "--data",
        default="diabetes_cleaned.csv",
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts",
    )

    args = parser.parse_args()

    if args.flow == "code":
        code_flow()

    elif args.flow == "api":
        api_flow()

    elif args.flow in ("train", "entrainement"):
        train_flow(args.data, args.output_dir)

    elif args.flow == "evaluate":
        evaluate_flow(args.data, args.output_dir)

    else:
        all_flow(args.data, args.output_dir)
