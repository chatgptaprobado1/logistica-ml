"""API FastAPI: expone el modelo en /predict.
Ejecutar:  uvicorn api:app --reload"""
import json
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tensorflow import keras

model = keras.models.load_model("modelo_logistica.keras")
scaler = joblib.load("scaler.pkl")
columnas = json.load(open("columnas.json"))

app = FastAPI(title="API ETA Logistica")


class Pedido(BaseModel):
    distancia_km: float = Field(gt=0, example=120)
    trafico: int = Field(ge=1, le=10, example=6)
    clima: int = Field(ge=0, le=1, example=0)
    peso_kg: float = Field(gt=0, example=100)
    vehiculo: Literal["moto", "auto", "camion"] = "camion"


def clasificar_riesgo(horas: float) -> str:
    return "Alto" if horas > 8 else "Medio" if horas > 4 else "Bajo"


@app.get("/")
def salud():
    return {"estado": "ok"}


@app.post("/predict")
def predict(p: Pedido):
    fila = {c: 0.0 for c in columnas}
    fila.update(distancia_km=p.distancia_km, trafico=p.trafico,
                clima=p.clima, peso_kg=p.peso_kg)
    fila[f"vehiculo_{p.vehiculo}"] = 1.0
    X = scaler.transform(pd.DataFrame([fila], columns=columnas))
    horas = max(float(model.predict(X, verbose=0)[0][0]), 0.0)
    return {"tiempo_estimado": round(horas, 1), "riesgo": clasificar_riesgo(horas)}
