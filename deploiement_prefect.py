"""Atelier 3 : déployer et servir localement les flows Prefect.

Lancer après avoir démarré `prefect server start` dans un autre terminal.
"""

from datetime import timedelta

from prefect import serve

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow


if __name__ == "__main__":
    deployments = [
        all_flow.to_deployment(name="ml-pipeline-all"),
        train_flow.to_deployment(
            name="ml-pipeline-train", interval=timedelta(days=1)
        ),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate"),
        code_flow.to_deployment(name="ml-pipeline-code"),
    ]
    serve(*deployments)
