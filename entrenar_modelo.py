"""Pasos 2 al 9 de la presentacion: carga, preprocesamiento, red neuronal,
entrenamiento, evaluacion, predicciones y grafico. Guarda el modelo para la API."""
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

# Paso 2: cargar datos
df = pd.read_csv("entregas.csv")
print(df.head())

# Paso 3: preprocesamiento
df = pd.get_dummies(df, columns=["vehiculo"], dtype=float)
X = df.drop("tiempo_entrega", axis=1)
y = df["tiempo_entrega"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Paso 4: red neuronal
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dense(32, activation="relu"),
    layers.Dense(1),
])

# Paso 5: compilar
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Paso 6: entrenamiento
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    verbose=2,
)

# Paso 7: evaluacion
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"MAE: {mae:.3f} horas | MSE: {loss:.3f}")

# Paso 8: predicciones
pred = model.predict(X_test[:5], verbose=0)
for real, p in zip(y_test[:5], pred):
    print(f"real={real:.2f} h  |  predicho={p[0]:.2f} h")

# Paso 9: visualizar entrenamiento
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.legend(["train", "validation"])
plt.savefig("entrenamiento.png", dpi=120)

# Guardar artefactos para la API
model.save("modelo_logistica.keras")
joblib.dump(scaler, "scaler.pkl")
with open("columnas.json", "w") as f:
    json.dump(list(X.columns), f)
print("Modelo guardado: modelo_logistica.keras, scaler.pkl, columnas.json")
