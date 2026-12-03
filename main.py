"""Interface CLI de l'Atelier 2 : modularisation du pipeline XGBoost."""

import argparse
import json
from pathlib import Path

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de prédiction de réadmission hospitalière"
    )
    parser.add_argument(
        "action",
        choices=[
            "prepare_data",
            "train_model",
            "evaluate_model",
            "save_model",
            "load_model",
            "train",
            "load",
        ],
        help="Fonction à tester ou pipeline complet à lancer",
    )
    parser.add_argument(
        "--data",
        default="diabetes_cleaned.csv",
        help="Chemin vers le dataset CSV nettoyé",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Dossier où enregistrer les artefacts (défaut : artifacts)",
    )
    args = parser.parse_args()

    if args.action == "prepare_data":
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(args.data)
        print("Préparation réussie !")
        print("X_train :", X_train.shape)
        print("X_test  :", X_test.shape)
        print("y_train :", y_train.shape)
        print("y_test  :", y_test.shape)
        print("Préprocesseur :", type(preprocessor).__name__)

    elif args.action == "train_model":
        # Le modèle doit être enregistré pour pouvoir l'évaluer plus tard,
        # dans une commande indépendante.
        X_train, _, y_train, _, preprocessor = prepare_data(args.data)
        model = train_model(X_train, y_train)
        paths = save_model(model, preprocessor, args.output_dir)
        print("Entraînement terminé. Modèle et préprocesseur enregistrés :")
        for path in paths:
            print("-", path)

    elif args.action == "evaluate_model":
        # Avec le même CSV, prepare_data reproduit la séparation déterministe
        # et la transformation du jeu de test utilisées à l'entraînement.
        _, X_test, _, y_test, _ = prepare_data(args.data)
        model, _ = load_model(args.output_dir)
        metrics = evaluate_model(model, X_test, y_test)
        print("Résultats d'évaluation :")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))

    elif args.action == "save_model":
        # On recharge les artefacts déjà entraînés pour tester séparément
        # la sauvegarde, sans relancer l'entraînement.
        model, preprocessor = load_model(args.output_dir)
        destination = (
            "artifacts_copy"
            if args.output_dir == "artifacts"
            else str(
                Path(args.output_dir).with_name(Path(args.output_dir).name + "_copy")
            )
        )
        paths = save_model(model, preprocessor, destination)
        print("Copie des artefacts sauvegardée :")
        for path in paths:
            print("-", path)

    elif args.action in ("load_model", "load"):
        model, preprocessor = load_model(args.output_dir)
        print("Modèle rechargé :", type(model).__name__)
        print("Préprocesseur rechargé :", type(preprocessor).__name__)

    elif args.action == "train":
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(args.data)
        print(f"Train : {X_train.shape} | Test : {X_test.shape}")
        model = train_model(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        paths = save_model(model, preprocessor, args.output_dir)
        print("Artefacts sauvegardés :", *paths, sep="\n- ")


if __name__ == "__main__":
    main()
