import streamlit as st
import joblib
import numpy as np

model = joblib.load("iris_model.pkl")
flower_names = joblib.load("flower_names.pkl")

st.title("Iris Flower Prediction App")
st.write("Enter flower measurements below.")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.0)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length", 1.0, 7.0, 2.0)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.5)

if st.button("Predict"):
    values = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(values)[0]
    st.success(f"Predicted Flower: {flower_names[prediction]}")
