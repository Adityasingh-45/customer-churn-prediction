from flask import Flask, render_template, request
import tensorflow as tf
import joblib
import pandas as pd
import os
import traceback
import time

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
    try:
        print("========== Prediction Started ==========")

        print("Step 1")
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

        print("Step 2")

        df = pd.DataFrame({
            "CreditScore": [CreditScore],
            "Geography": [Geography],
            "Gender": [Gender],
            "Age": [Age],
            "Tenure": [Tenure],
            "Balance": [Balance],
            "NumOfProducts": [NumOfProducts],
            "HasCrCard": [HasCrCard],
            "IsActiveMember": [IsActiveMember],
            "EstimatedSalary": [EstimatedSalary]
        })

        print("Step 3")

        df["Gender"] = label_encoder.transform(df["Gender"])

        print("Step 4")

        start = time.time()
        x = column_transformer.transform(df)
        print("Step 5 - Column Transformer Time:", time.time() - start)

        start = time.time()
        x = scaler.transform(x)
        print("Step 6 - Scaling Time:", time.time() - start)

        start = time.time()
        prediction = model.predict(x, verbose=0)
        print("Step 7 - Prediction Time:", time.time() - start)

        probability = float(prediction[0][0])

        if probability >= 0.5:
            result = "Customer Will Exit ❌"
        else:
            result = "Customer Will Stay ✅"

        print("========== Prediction Completed ==========")

        return render_template(
            "index.html",
            prediction_text=result,
            probability=round(probability * 100, 2)
        )

    except Exception as e:
        print("========== ERROR ==========")
        traceback.print_exc()
        return f"<h2>Error:</h2><pre>{str(e)}</pre>"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)