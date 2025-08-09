import streamlit as st
import pandas as pd
import joblib

# Load model dan preprocessor
model = joblib.load('model_uas.pkl')
preprocessor = joblib.load('preprocessor.pkl')

numerical_features = ['Age', 'Family size', 'latitude', 'longitude']
categorical_features = ['Gender', 'Marital Status', 'Occupation', 'Monthly Income', 'Educational Qualifications', 'Feedback']

# Ambil kelas asli dari preprocessor untuk tiap kategori
cat_categories = preprocessor.named_transformers_['cat'].categories_

# Input numerik
age = st.number_input('Umur', min_value=18, max_value=100, value=30)
family_size = st.number_input('Jumlah Anggota Keluarga', min_value=1, max_value=20, value=3)
latitude = st.number_input('Latitude', format="%.6f", value=0.0)
longitude = st.number_input('Longitude', format="%.6f", value=0.0)

# Input kategori dengan pilihan valid
gender = st.selectbox('Jenis Kelamin', cat_categories[0])
marital_status = st.selectbox('Status Pernikahan', cat_categories[1])
occupation = st.selectbox('Pekerjaan', cat_categories[2])
monthly_income = st.selectbox('Pendapatan Bulanan', cat_categories[3])
educational_qualifications = st.selectbox('Tingkat Pendidikan', cat_categories[4])
feedback = st.selectbox('Feedback', cat_categories[5])

# Buat DataFrame input user
input_dict = {
    'Age': age,
    'Family size': family_size,
    'latitude': latitude,
    'longitude': longitude,
    'Gender': gender,
    'Marital Status': marital_status,
    'Occupation': occupation,
    'Monthly Income': monthly_income,
    'Educational Qualifications': educational_qualifications,
    'Feedback': feedback
}

input_df = pd.DataFrame([input_dict])

# Tombol prediksi
if st.button('Prediksi'):
    try:
        X_processed = preprocessor.transform(input_df)
        prediction = model.predict(X_processed)
        st.success(f'Hasil Prediksi: {prediction[0]}')
    except Exception as e:
        st.error(f"Terjadi error saat prediksi: {e}")
