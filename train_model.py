import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_experiment("Student Performance Prediction")

data = pd.read_csv("data/student_data.csv")

X = data.drop("Exam_Score",axis=1)
y = data["Exam_Score"]

x_train,x_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

with mlflow.start_run():

    model = LinearRegression()

    model.fit(x_train,y_train)

    preds = model.predict(x_test)

    mse = mean_squared_error(y_test,preds)
    r2 = r2_score(y_test,preds)

    mlflow.log_param("model_type","LinearRegression")

    mlflow.log_metric("MSE",mse)
    mlflow.log_metric("R2",r2)

    mlflow.sklearn.log_model(model,"model")

    joblib.dump(model,"student_model.pkl")

    print("Model trained successfully")