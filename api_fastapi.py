from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model


BASE_DIR = Path(__file__).resolve().parent

model = None
preprocessor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, preprocessor

    model, preprocessor = load_model(BASE_DIR / "artifacts")
    yield


app = FastAPI(
    title="Hospital Readmission Prediction API",
    description="API de prédiction de réadmission hospitalière à 30 jours",
    version="1.0.0",
    lifespan=lifespan,
)


class PatientData(BaseModel):
    features: dict[str, str | int | float | bool | None] = Field(
        description="Caractéristiques du patient avant prétraitement"
    )


@app.get("/")
def accueil():
    return {"message": "API Hospital Readmission opérationnelle"}


@app.post("/predict")
def predict(patient: PatientData):
    try:
        if model is None or preprocessor is None:
            raise HTTPException(
                status_code=503,
                detail="Modèle non chargé",
            )

        # Construire une ligne de données à partir du JSON
        X = pd.DataFrame([patient.features])

        # Vérifier les caractéristiques attendues
        expected = list(preprocessor.feature_names_in_)
        missing = [col for col in expected if col not in X.columns]

        if missing:
            raise HTTPException(
                status_code=422,
                detail={"missing_features": missing},
            )

        # Respecter l'ordre des colonnes utilisé à l'entraînement
        X = X[expected]

        # Appliquer le même prétraitement que pendant l'entraînement
        X_transformed = preprocessor.transform(X)

        # Effectuer la prédiction
        prediction = int(model.predict(X_transformed)[0])
        probability = float(model.predict_proba(X_transformed)[0][1])

        return {
            "prediction": prediction,
            "probability_readmission": round(probability, 4),
            "risk": "Réadmission prédite" if prediction == 1
                    else "Pas de réadmission prédite",
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prédiction",
        ) from error
