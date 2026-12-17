import json, io, contextlib
import numpy as np
import pandas as pd
import streamlit as st

@st.cache_resource
def muat_model(path="regresi_rumah.ipynb"):
    nb = json.load(open(path, encoding="utf-8"))
    ns = {}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        src = "\n".join(l for l in src.splitlines() if "matplotlib" not in l)  # matplotlib hanya untuk grafik
        if "plt." in src:
            continue                                                            # lewati sel grafik
        with contextlib.redirect_stdout(io.StringIO()):
            exec(src, ns)
    return ns

NB = muat_model()
MODEL = NB["regresi"]                                #
y_test, y_est = NB["y_test"], NB["y_estimasi"]
MAE = NB["mean_absolute_error"](y_test, y_est)
MSE = NB["mean_squared_error"](y_test, y_est)
RMSE = float(np.sqrt(MSE))
R2 = NB["r2_score"](y_test, y_est)


st.set_page_config(page_title="Prediksi Harga Rumah")
st.title("Prediksi Harga Rumah")


st.subheader("Masukkan data rumah")
c1, c2 = st.columns(2)
luas = c1.number_input("Luas (m²)", min_value=1, value=120, step=1)
kamar = c2.number_input("Jumlah kamar", min_value=1, value=3, step=1)
kamar_mandi = c1.number_input("Jumlah kamar mandi", min_value=1, value=2, step=1)
usia = c2.number_input("Usia rumah (tahun)", min_value=0, value=15, step=1)
jarak = c1.number_input("Jarak ke kota (km)", min_value=0.1, value=12.0, step=0.1)

if st.button("Prediksi", type="primary", width="stretch"):
    harga = float(MODEL.predict([[luas, kamar, kamar_mandi, usia, jarak]])[0][0])
    st.success(f"Estimasi harga: **Rp {harga:,.0f} juta**".replace(",", "."))


st.write("Koefisien hasil training")
st.dataframe(NB["koef"], hide_index=True, width="stretch")
st.write(f"Intercept: **{NB['regresi'].intercept_[0]:.4f}**")

