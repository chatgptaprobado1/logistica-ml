"""Dashboard logistico ML (Streamlit).
1) Levantar la API:  uvicorn api:app --reload
2) Ejecutar:         streamlit run dashboard.py"""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Dashboard Logistico ML", layout="wide")
st.title("DASHBOARD LOGISTICO ML")


@st.cache_data
def cargar_historico() -> pd.DataFrame:
    return pd.read_csv("pedidos_logisticos.csv", parse_dates=["fecha"])


try:
    historico = cargar_historico()
except FileNotFoundError:
    st.error("Falta pedidos_logisticos.csv. Ejecuta primero: python generar_pedidos.py")
    st.stop()

if "nuevos" not in st.session_state:
    st.session_state.nuevos = []

hoy = historico["fecha"].max()

# --- KPIs superiores (se rellenan al final, cuando ya se proceso el formulario) ---
zona_kpis = st.container()
st.divider()

# --- Formulario de prediccion ---
st.subheader("Formulario de prediccion")
c1, c2, c3, c4, c5 = st.columns(5)
distancia = c1.number_input("Distancia (km)", 1.0, 1000.0, 120.0)
trafico = c2.slider("Trafico (1-10)", 1, 10, 6)
clima = c3.selectbox("Clima", [0, 1], format_func=lambda x: "Normal" if x == 0 else "Adverso")
peso = c4.number_input("Peso (kg)", 1.0, 5000.0, 100.0)
vehiculo = c5.selectbox("Vehiculo", ["moto", "auto", "camion"])

if st.button("PREDECIR", type="primary"):
    payload = dict(distancia_km=distancia, trafico=trafico, clima=clima,
                   peso_kg=peso, vehiculo=vehiculo)
    try:
        r = requests.post(API_URL, json=payload, timeout=10).json()
        st.session_state.nuevos.append({
            "pedido": f"N{len(st.session_state.nuevos) + 1:04d}",
            "fecha": hoy, "distancia_km": distancia, "trafico": trafico,
            "clima": clima, "peso_kg": peso, "vehiculo": vehiculo,
            "eta_h": r["tiempo_estimado"], "tiempo_real_h": None,
            "estado": "En ruta", "riesgo": r["riesgo"],
        })
        st.success(f"Resultado ETA: {r['tiempo_estimado']} horas  |  Riesgo: {r['riesgo']}")
    except Exception as e:
        st.error(f"No se pudo conectar con la API (esta corriendo uvicorn?): {e}")

# Historico + pedidos nuevos
df = historico
if st.session_state.nuevos:
    df = pd.concat([pd.DataFrame(st.session_state.nuevos), historico], ignore_index=True)

# --- KPIs ---
df_hoy = df[df["fecha"] == hoy]
with zona_kpis:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pedidos hoy", len(df_hoy))
    k2.metric("ETA promedio hoy (h)", round(df_hoy["eta_h"].mean(), 1))
    k3.metric("Pedidos de riesgo alto (hoy)", int((df_hoy["riesgo"] == "Alto").sum()))
    cerrados = df[df["estado"] != "En ruta"]
    k4.metric("% entregas retrasadas", f"{(cerrados['estado'] == 'Retrasado').mean() * 100:.1f}%")

# --- Alertas ---
alto_en_ruta = df[(df["riesgo"] == "Alto") & (df["estado"] == "En ruta")]
if len(alto_en_ruta):
    st.warning(f"Alerta: {len(alto_en_ruta)} pedido(s) en ruta con riesgo ALTO de retraso.")

st.divider()

# --- Tabla de pedidos ---
st.subheader("Tabla de pedidos")
tabla = df.sort_values("fecha", ascending=False, kind="stable").head(50)
tabla = tabla[["pedido", "fecha", "vehiculo", "distancia_km", "eta_h", "riesgo", "estado"]]
tabla.columns = ["Pedido", "Fecha", "Vehiculo", "Distancia (km)", "ETA (h)", "Riesgo", "Estado"]
st.dataframe(tabla, hide_index=True)

st.divider()

# --- Graficos ---
st.subheader("Graficos")
g1, g2, g3 = st.columns(3)

with g1:
    st.markdown("**ETA por vehiculo (h)**")
    st.bar_chart(df.groupby("vehiculo")["eta_h"].mean().round(2))

with g2:
    st.markdown("**Entregas retrasadas por semana**")
    retrasadas = (df[df["estado"] == "Retrasado"].set_index("fecha")
                  .resample("W").size().rename("retrasadas"))
    st.bar_chart(retrasadas)

with g3:
    st.markdown("**Tendencia semanal: ETA promedio (h)**")
    tendencia = df.set_index("fecha")["eta_h"].resample("W").mean().round(2)
    st.line_chart(tendencia)
