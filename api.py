import json

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="ETA Logística", page_icon="🚚", layout="wide")

# ---------- Estilos ----------
st.markdown("""
<style>
.header {
    background: linear-gradient(135deg, #1e3a8a, #3b82f6);
    padding: 28px 32px; border-radius: 16px; color: white; margin-bottom: 24px;
}
.header h1 { margin: 0; font-size: 2rem; }
.header p { margin: 4px 0 0 0; opacity: .85; }
.card {
    background: #ffffff; border-radius: 16px; padding: 24px;
    box-shadow: 0 4px 14px rgba(0,0,0,.08); text-align: center;
}
.card .label { color: #6b7280; font-size: .9rem; text-transform: uppercase; letter-spacing: .05em; }
.card .value { font-size: 2.6rem; font-weight: 700; color: #111827; margin-top: 6px; }
.badge {
    display: inline-block; padding: 6px 18px; border-radius: 999px;
    color: white; font-weight: 700; font-size: 1.4rem; margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header">
    <h1>🚚 Estimador de Tiempo de Entrega</h1>
    <p>Predicción de ETA y nivel de riesgo con red neuronal</p>
</div>
""", unsafe_allow_html=True)


# ---------- Modelo ----------
@st.cache_resource
def cargar():
    model = keras.models.load_model("modelo_logistica.keras")
    scaler = joblib.load("scaler.pkl")
    with open("columnas.json") as f:
        columnas = json.load(f)
    return model, scaler, columnas


model, scaler, columnas = cargar()


def predecir(distancia, trafico, clima, peso, vehiculo):
    fila = {c: 0.0 for c in columnas}
    fila.update(distancia_km=distancia, trafico=trafico, clima=clima, peso_kg=peso)
    fila[f"vehiculo_{vehiculo}"] = 1.0
    X = scaler.transform(pd.DataFrame([fila], columns=columnas))
    return max(float(model.predict(X, verbose=0)[0][0]), 0.0)


def riesgo(horas):
    if horas > 8:
        return "Alto", "#dc2626"
    if horas > 4:
        return "Medio", "#f59e0b"
    return "Bajo", "#16a34a"


def formato_horas(h):
    return f"{int(h)} h {int(round((h - int(h)) * 60))} min"


# ---------- Entradas ----------
with st.sidebar:
    st.header("📦 Datos del envío")
    distancia = st.number_input("Distancia (km)", min_value=1.0, value=120.0, step=10.0)
    peso = st.number_input("Peso (kg)", min_value=1.0, value=100.0, step=10.0)
    vehiculo = st.selectbox("Vehículo", ["moto", "auto", "camion"], index=2)
    trafico = st.slider("Nivel de tráfico", 1, 10, 6)
    clima = st.radio("Clima", [0, 1], format_func=lambda x: "☀️ Despejado" if x == 0 else "🌧️ Adverso",
                     horizontal=True)
    calcular = st.button("Calcular ETA", type="primary", use_container_width=True)

# ---------- Resultado ----------
horas = predecir(distancia, trafico, clima, peso, vehiculo)
nivel, color = riesgo(horas)

c1, c2, c3 = st.columns(3)
c1.markdown(f"""<div class="card"><div class="label">Tiempo estimado</div>
<div class="value">{formato_horas(horas)}</div></div>""", unsafe_allow_html=True)
c2.markdown(f"""<div class="card"><div class="label">Riesgo de retraso</div>
<span class="badge" style="background:{color}">{nivel}</span></div>""", unsafe_allow_html=True)
c3.markdown(f"""<div class="card"><div class="label">Distancia / Vehículo</div>
<div class="value" style="font-size:1.8rem">{distancia:.0f} km · {vehiculo.capitalize()}</div></div>""",
            unsafe_allow_html=True)

# ---------- Gráfico ----------
st.markdown("### 📈 ETA según la distancia")
distancias = [max(10, distancia * f) for f in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2)]
datos = pd.DataFrame({
    "Distancia (km)": [round(d) for d in distancias],
    "Horas": [predecir(d, trafico, clima, peso, vehiculo) for d in distancias],
}).set_index("Distancia (km)")
st.line_chart(datos)

# ---------- Historial ----------
with st.expander("📋 Ver datos de entregas (entregas.csv)"):
    try:
        st.dataframe(pd.read_csv("entregas.csv"), use_container_width=True)
    except FileNotFoundError:
        st.info("No se encontró entregas.csv")
