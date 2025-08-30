from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("fraud_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        # Collect input values
        transaction_type = request.form["type"]
        amount = float(request.form["amount"])
        oldbalanceOrg = float(request.form["oldbalanceOrg"])
        newbalanceOrig = float(request.form["newbalanceOrig"])
        oldbalanceDest = float(request.form["oldbalanceDest"])
        newbalanceDest = float(request.form["newbalanceDest"])

        # Compute engineered features (same as in training)
        balanceDiffOrig = oldbalanceOrg - newbalanceOrig
        balanceDiffDest = oldbalanceDest - newbalanceDest

        # Create dataframe with the same column names as training
        input_df = pd.DataFrame([{
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "balanceDiffOrig": balanceDiffOrig,
            "balanceDiffDest": balanceDiffDest
        }])

        # Predict
        prediction = model.predict(input_df)[0]
        result = "Fraudulent Transaction 🚨" if prediction == 1 else "Legit Transaction ✅"

        return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)
