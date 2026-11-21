"""Genera entregas.csv sintetico (ya que el curso no entrega el archivo)."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000

vehiculo = rng.choice(["moto", "auto", "camion"], n, p=[0.3, 0.3, 0.4])
distancia = rng.uniform(2, 300, n).round(1)
trafico = rng.integers(1, 11, n)          # 1 (fluido) a 10 (muy congestionado)
clima = rng.integers(0, 2, n)             # 0 = normal, 1 = adverso (lluvia)
peso = rng.uniform(1, 500, n).round(1)

velocidad = pd.Series(vehiculo).map({"moto": 45, "auto": 55, "camion": 60}).values
tiempo = (
    distancia / velocidad * (1 + 0.06 * trafico)
    + clima * 0.4
    + peso * 0.003
    + 0.3
    + rng.normal(0, 0.3, n)
).clip(min=0.2).round(2)

df = pd.DataFrame({
    "distancia_km": distancia, "trafico": trafico, "clima": clima,
    "peso_kg": peso, "vehiculo": vehiculo, "tiempo_entrega": tiempo,
})
df.to_csv("entregas.csv", index=False)
print(f"entregas.csv creado con {len(df)} filas")
print(df.head())
