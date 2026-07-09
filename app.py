from flask import Flask, render_template, request
import tensorflow as tf
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and preprocessors
model = tf.keras.models.load_model("Customer_Churn_ANN.keras")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder_gender.pkl")
column_transformer = joblib.load("column_transformer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    CreditScore = float(request.form["CreditScore"])
    Geography = request.form["Geography"]
    Gender = request.form["Gender"]
    Age = float(request.form["Age"])
    Tenure = float(request.form["Tenure"])
    Balance = float(request.form["Balance"])
    NumOfProducts = float(request.form["NumOfProducts"])
    HasCrCard = int(request.form["HasCrCard"])
    IsActiveMember = int(request.form["IsActiveMember"])
    EstimatedSalary = float(request.form["EstimatedSalary"])

    # DataFrame
    df = pd.DataFrame({
        "CreditScore":[CreditScore],
        "Geography":[Geography],
        "Gender":[Gender],
        "Age":[Age],
        "Tenure":[Tenure],
        "Balance":[Balance],
        "NumOfProducts":[NumOfProducts],
        "HasCrCard":[HasCrCard],
        "IsActiveMember":[IsActiveMember],
        "EstimatedSalary":[EstimatedSalary]
    })

    # Encode Gender
    df["Gender"] = label_encoder.transform(df["Gender"])

    # Transform Geography
    x = column_transformer.transform(df)

    # Scale
    x = scaler.transform(x)

    # Prediction
    prediction = model.predict(x)

    probability = prediction[0][0]

    if probability >= 0.5:
        result = "Customer Will Exit ❌"
    else:
        result = "Customer Will Stay ✅"

    return render_template(
        "index.html",
        prediction_text=result,
        probability=round(probability * 100, 2)
    )


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)