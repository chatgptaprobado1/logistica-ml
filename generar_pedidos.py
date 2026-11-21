"""Crea pedidos_logisticos.csv: la 'Base de Datos' historica de la diapositiva.
Usa el modelo entrenado para calcular el ETA de cada pedido.
Ejecutar DESPUES de entrenar_modelo.py:  python generar_pedidos.py"""
import json
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

rng = np.random.default_rng(7)
n, n_hoy = 600, 25

model = keras.models.load_model("modelo_logistica.keras")
scaler = joblib.load("scaler.pkl")
columnas = json.load(open("columnas.json"))

# Fechas: ~8 semanas hacia atras + varios pedidos de hoy
hoy = pd.Timestamp.today().normalize()
dias_atras = np.concatenate([rng.integers(1, 56, n - n_hoy), np.zeros(n_hoy, dtype=int)])
fechas = hoy - pd.to_timedelta(dias_atras, unit="D")

vehiculo = rng.choice(["moto", "auto", "camion"], n, p=[0.3, 0.3, 0.4])
df = pd.DataFrame({
    "fecha": fechas,
    "distancia_km": rng.uniform(2, 300, n).round(1),
    "trafico": rng.integers(1, 11, n),
    "clima": rng.integers(0, 2, n),
    "peso_kg": rng.uniform(1, 500, n).round(1),
    "vehiculo": vehiculo,
}).sort_values("fecha").reset_index(drop=True)

# ETA predicho por el modelo
X = pd.get_dummies(df.drop(columns="fecha"), columns=["vehiculo"], dtype=float)
X = X.reindex(columns=columnas, fill_value=0.0)
df["eta_h"] = model.predict(scaler.transform(X), verbose=0).ravel().clip(min=0.2).round(1)

# Tiempo real: el ETA mas algo de ruido y retrasos ocasionales
retraso = np.where(rng.random(n) < 0.18, rng.exponential(1.5, n), 0)
df["tiempo_real_h"] = (df["eta_h"] + rng.normal(0, 0.3, n) + retraso).clip(lower=0.2).round(1)

# Estado: los de hoy aun estan en ruta (en su mayoria)
df["estado"] = np.where(df["tiempo_real_h"] > df["eta_h"] + 0.75, "Retrasado", "Entregado")
es_hoy = df["fecha"] == hoy
df.loc[es_hoy & (rng.random(n) < 0.6), "estado"] = "En ruta"
df.loc[df["estado"] == "En ruta", "tiempo_real_h"] = np.nan

df["riesgo"] = np.where(df["eta_h"] > 8, "Alto", np.where(df["eta_h"] > 4, "Medio", "Bajo"))
df.insert(0, "pedido", [f"P{i:04d}" for i in range(1, n + 1)])

df.to_csv("pedidos_logisticos.csv", index=False)
print(f"pedidos_logisticos.csv creado con {len(df)} pedidos")
print(df["estado"].value_counts())
