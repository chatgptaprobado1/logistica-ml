# Prediccion de tiempo de entrega (ETA) - Logistica con TensorFlow/Keras

Problema de **regresion**: predecir las horas que tarda un envio segun distancia,
trafico, clima, peso y tipo de vehiculo.

## Ejecucion (en orden)
```bash
pip install -r requirements.txt
python generar_datos.py        # crea entregas.csv (o usa tu propio CSV)
python entrenar_modelo.py      # entrena y guarda modelo + scaler + columnas
uvicorn api:app --reload       # terminal 2: API en http://127.0.0.1:8000/docs
streamlit run dashboard.py     # terminal 3: dashboard
```

## Flujo
ERP/Cliente -> API FastAPI (/predict) -> Modelo TensorFlow -> ETA + riesgo -> Dashboard Streamlit

## Ejemplo de uso de la API
POST /predict
{"distancia_km":120,"trafico":6,"clima":0,"peso_kg":100,"vehiculo":"camion"}
-> {"tiempo_estimado": 3.4, "riesgo": "Bajo"}
