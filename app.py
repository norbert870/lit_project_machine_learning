import streamlit as st
import torch
import numpy as np
from model import IrisModel
from utils import load_data

model = IrisModel()
model.load_state_dict(torch.load("iris_model.pth"))
model.eval()

_, _, _, _, scaler = load_data()

st.title("Iris Classifier")

st.write("Podaj parametry kwiatu:")

sepal_length = st.slider("Sepal length", 4.0, 8.0, 5.0)
sepal_width = st.slider("Sepal width", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal length", 1.0, 7.0, 4.0)
petal_width = st.slider("Petal width", 0.1, 2.5, 1.0)

input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
input_data = scaler.transform(input_data)

input_tensor = torch.FloatTensor(input_data)

with torch.no_grad():
    output = model(input_tensor)
    _, predicted = torch.max(output, 1)

classes = ["Setosa", "Versicolor", "Virginica"]

st.subheader(f"Predykcja: {classes[predicted.item()]}")