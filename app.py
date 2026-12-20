
import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="Prediksi Kekuatan Beton",
    page_icon="🏗️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("model_concrete.pkl")

@st.cache_data
def load_info():
    with open("model_info.json", "r") as f:
        return json.load(f)

st.title("🏗️ Prediksi Kekuatan Tekan Beton")
st.write(
    "Aplikasi ini digunakan untuk memprediksi "
    "kekuatan tekan beton berdasarkan komposisi bahan."
)

try:
    model = load_model()
    info = load_info()

except FileNotFoundError:
    st.error("File model atau informasi model tidak ditemukan.")
    st.stop()

st.subheader("Masukkan Data Beton")

defaults = info["default"]

with st.form("form_prediksi"):

    cement = st.number_input(
        "Cement", min_value=0.0,
        value=float(defaults["cement"])
    )

    slag = st.number_input(
        "Blast Furnace Slag", min_value=0.0,
        value=float(defaults["blast_furnace_slag"])
    )

    fly_ash = st.number_input(
        "Fly Ash", min_value=0.0,
        value=float(defaults["fly_ash"])
    )

    water = st.number_input(
        "Water", min_value=0.0,
        value=float(defaults["water"])
    )

    superplasticizer = st.number_input(
        "Superplasticizer", min_value=0.0,
        value=float(defaults["superplasticizer"])
    )

    coarse = st.number_input(
        "Coarse Aggregate", min_value=0.0,
        value=float(defaults["coarse_aggregate"])
    )

    fine = st.number_input(
        "Fine Aggregate", min_value=0.0,
        value=float(defaults["fine_aggregate"])
    )

    age = st.number_input(
        "Age (hari)", min_value=1,
        max_value=365,
        value=int(defaults["age"])
    )

    tombol = st.form_submit_button("Prediksi Kekuatan Beton")

if tombol:
    try:
        data = pd.DataFrame([{
            "cement": cement,
            "blast_furnace_slag": slag,
            "fly_ash": fly_ash,
            "water": water,
            "superplasticizer": superplasticizer,
            "coarse_aggregate": coarse,
            "fine_aggregate": fine,
            "age": age
        }])

        if data.isnull().any().any():
            st.error("Input tidak boleh kosong.")
        else:
            hasil = model.predict(data)[0]

            st.success("Prediksi berhasil dilakukan!")
            st.metric(
                "Prediksi Kekuatan Tekan Beton",
                f"{hasil:.2f} MPa"
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan prediksi: {e}")

st.divider()

st.subheader("Informasi Model")

st.write("Dataset:", info["dataset"])
st.write("Algoritma:", info["algoritma"])
st.write("Jumlah Data:", info["jumlah_data"])
st.write("Jumlah Fitur:", len(info["fitur"]))

st.write("Hasil Evaluasi Model:")
st.write(f"MAE: {info['MAE']:.4f}")
st.write(f"MSE: {info['MSE']:.4f}")
st.write(f"RMSE: {info['RMSE']:.4f}")
st.write(f"R2 Score: {info['R2']:.4f}")

st.subheader("Visualisasi Model")

model_rf = model.named_steps["regressor"]

importance = pd.Series(
    model_rf.feature_importances_,
    index=info["fitur"]
).sort_values()

st.bar_chart(importance)
