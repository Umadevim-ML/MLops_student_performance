import joblib
import numpy as np

model = joblib.load("student_model.pkl")

sample_input = np.array([[5,7,85,70,1]])

prediction = model.predict(sample_input)

print("Predicted Exam Score:",prediction)