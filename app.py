from flask import Flask, render_template, request
import tensorflow as tf
import joblib
import pandas as pd
import os
import traceback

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

        # Create DataFrame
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

        print("\nOriginal Input:")
        print(df)

        # Encode Gender
        df["Gender"] = label_encoder.transform(df["Gender"])

        print("\nAfter Gender Encoding:")
        print(df)

        # One Hot Encoding
        x = column_transformer.transform(df)

        print("\nAfter Column Transformer:")
        print(x)

        # Scaling
        x = scaler.transform(x)

        print("\nAfter Scaling:")
        print(x)

        # Prediction
        prediction = model.predict(x)

        probability = float(prediction[0][0])

        if probability >= 0.5:
            result = "Customer Will Exit ❌"
        else:
            result = "Customer Will Stay ✅"

        return render_template(
            "index.html",
            prediction_text=result,
            probability=round(probability * 100, 2)
        )

    except Exception as e:
        traceback.print_exc()
        return f"<h2>Error:</h2><pre>{str(e)}</pre>"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)