import streamlit as st
import numpy as np
import pickle
import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.title("🌸 Prediksi Kategori Bunga Iris")
st.write("Masukkan empat fitur bunga Iris untuk memprediksi kategorinya menggunakan model Machine Learning.")

model_path = "model_iris.pkl"

if not os.path.exists(model_path):
    st.write("🔄 Model belum ada, sedang dilatih terlebih dahulu...")
    iris = load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    with open(model_path, "wb") as file:
        pickle.dump(model, file)
    st.success("✅ Model berhasil dilatih dan disimpan ke 'model_iris.pkl'!")

with open(model_path, "rb") as file:
    model = pickle.load(file)

sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

if st.button("Prediksi"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    iris_labels = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    hasil = iris_labels[prediction]
    st.success(f"Hasil Prediksi: **{hasil}** 🌼")
