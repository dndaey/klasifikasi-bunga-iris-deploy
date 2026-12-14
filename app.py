import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

# Menentukan path absolut direktori file app.py berada
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'knn_model.pkl')
scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')

# Memuat model dan scaler secara aman
with open(model_path, 'rb') as model_file:
    model = pickle.load(model_file)

with open(scaler_path, 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

st.title("Aplikasi Klasifikasi Bunga Iris")
st.write("Aplikasi ini mendukung prediksi satu per satu secara manual atau prediksi massal dengan mengunggah berkas CSV.")

# Membuat menu tab untuk memilih metode input
tab1, tab2 = st.tabs(["Prediksi Manual", "Unggah Berkas CSV"])

with tab1:
    st.header("Input Data Manual")
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1, key="sl")
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5, key="sw")
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4, key="pl")
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2, key="pw")

    if st.button("Prediksi Manual", key="btn_manual"):
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        st.success(f"Hasil Prediksi Spesies Bunga Iris: **{prediction}**")

with tab2:
    st.header("Prediksi Massal via CSV")
    st.write("Unggah file CSV yang memiliki 4 kolom fitur numerik berikut secara berurutan: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`.")
    
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Membaca file CSV
            input_df = pd.read_csv(uploaded_file)
            st.write("Pratinjau Data yang Diunggah:")
            st.dataframe(input_df.head())
            
            # Memastikan kolom yang dibutuhkan ada
            required_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
            if all(col in input_df.columns for col in required_cols):
                # Mengambil fitur numerik
                features = input_df[required_cols]
                
                # Melakukan normalisasi skala
                features_scaled = scaler.transform(features)
                
                # Melakukan prediksi massal
                predictions = model.predict(features_scaled)
                
                # Menambahkan kolom hasil prediksi ke DataFrame asli
                input_df['predicted_species'] = predictions
                
                st.write("Hasil Prediksi:")
                st.dataframe(input_df)
                
                # Tombol untuk mengunduh hasil prediksi
                csv_data = input_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Unduh Hasil Prediksi (CSV)",
                    data=csv_data,
                    file_name="hasil_prediksi_iris.csv",
                    mime="text/csv"
                )
            else:
                st.error(f"Format kolom CSV tidak sesuai. Pastikan file memiliki kolom-kolom: {required_cols}")
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses file: {e}")
