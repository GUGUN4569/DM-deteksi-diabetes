import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. CONFIG Halaman Streamlit
st.set_page_config(
    page_title="Sistem Deteksi Dini Diabetes",
    page_icon="🏥",
    layout="centered"
)

# 2. LOAD MODEL DAN SCALER YANG SUDAH DI-TRAIN
@st.cache_resource # Menggunakan cache agar model tidak di-load ulang setiap kali user mengklik tombol
def load_sistem():
    with open('model_diabetes.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('scaler_diabetes.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    return model, scaler

try:
    model, scaler = load_sistem()
except FileNotFoundError:
    st.error("Error: File 'model_diabetes.pkl' atau 'scaler_diabetes.pkl' tidak ditemukan! Jalankan 'train_model.py' terlebih dahulu.")
    st.stop()

# 3. INTERFACE APLIKASI
st.title("🏥 Sistem Deteksi Dini Diabetes")
st.write("Masukkan data medis pasien di bawah ini untuk melakukan prediksi risiko diabetes secara dini.")
st.markdown("---")

# Membuat form input menggunakan kolom agar tampilan rapi
col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.number_input("Jumlah Kehamilan (Pregnancies)", min_value=0, max_value=20, value=0, step=1)
    Glucose = st.number_input("Kadar Glukosa Darah 2 Jam PP (Glucose)", min_value=0, max_value=300, value=120)
    BloodPressure = st.number_input("Tekanan Darah Diastolik (BloodPressure) [mm Hg]", min_value=0, max_value=150, value=70)
    SkinThickness = st.number_input("Ketebalan Lipatan Kulit Trisep (SkinThickness) [mm]", min_value=0, max_value=100, value=20)

with col2:
    Insulin = st.number_input("Kadar Insulin Serum 2 Jam (Insulin) [mu U/ml]", min_value=0, max_value=900, value=80)
    BMI = st.number_input("Indeks Massa Tubuh / BMI (Body Mass Index)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    DiabetesPedigreeFunction = st.number_input("Faktor Riwayat Keluarga (Diabetes Pedigree Function)", min_value=0.000, max_value=3.000, value=0.500, format="%.3f", step=0.001)
    Age = st.number_input("Usia (Age) [Tahun]", min_value=1, max_value=120, value=30)

st.markdown("---")

# 4. PROSES PREDIKSI KETIKA TOMBOL DIKLIK
if st.button("Lakukan Deteksi Dini", type="primary"):
    
    # Memasukkan input user ke dalam array 2D sesuai urutan kolom dataset asli
    input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])
    
    # Lakukan standarisasi menggunakan scaler yang sudah dimuat
    input_scaled = scaler.transform(input_data)
    
    # Lakukan prediksi risiko (0 atau 1)
    prediksi = model.predict(input_scaled)
    
    # Lakukan prediksi probabilitas/kemungkinan (berapa persen keyakinan model)
    probabilitas = model.predict_proba(input_scaled)[0][prediksi[0]] * 100
    
    # Tampilkan Hasil Ke Layar
    st.subheader("Hasil Analisis Medis:")
    
    if prediksi[0] == 1:
        st.error(f"⚠️ **Hasil Prediksi: Berisiko Tinggi Diabetes**")
        st.write(f"Tingkat keyakinan sistem: **{probabilitas:.2f}%**")
        st.info("💡 *Saran: Segera lakukan konsultasi lebih lanjut dengan dokter spesialis penyakit dalam dan lakukan tes laboratorium formal (HbA1c).*")
    else:
        st.success(f"✅ **Hasil Prediksi: Risiko Rendah / Normal**")
        st.write(f"Tingkat keyakinan sistem: **{probabilitas:.2f}%**")
        st.info("💡 *Saran: Tetap jaga pola makan sehat, rutin berolahraga, dan lakukan pemeriksaan kesehatan berkala.*")