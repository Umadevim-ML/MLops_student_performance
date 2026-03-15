import streamlit as st
import numpy as np
import joblib

model = joblib.load("student_model.pkl")

st.set_page_config(page_title="Student Score Predictor")

st.title("Student Performance Predictor")

st.write("Enter student details")

hours = st.number_input("Hours Studied",1,12)
sleep = st.number_input("Sleep Hours",4,10)
attendance = st.slider("Attendance %",50,100)
previous = st.number_input("Previous Score",0,100)
extra = st.selectbox("Extracurricular Activities",[0,1])

input_data = np.array([[hours,sleep,attendance,previous,extra]])

if st.button("Predict Score"):

    prediction = model.predict(input_data)

    st.success(f"Predicted Exam Score: {prediction[0]:.2f}")