from flask import Flask, request, jsonify, send_file, make_response
import pickle
import numpy as np

import pandas as pd

# Cargar ambos modelos
breast_cancer_model = pickle.load(open("breast_cancer.pkl", "rb"))
heart_disease_model = pickle.load(open("heart_disease_model.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    response = make_response(send_file("index.html"))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = data["features"]

    if len(features) != 30:
        return jsonify({"error": "Se requieren 30 features para cáncer"}), 400

    features = np.array(features).reshape(1, -1)
    prediction = breast_cancer_model.predict(features)[0]
    probabilities = breast_cancer_model.predict_proba(features)[0].tolist()

    return jsonify({"prediction": int(prediction), "probabilities": probabilities})

@app.route("/predict_heart", methods=["POST"])
def predict_heart():
    data = request.json
    # Recibimos un diccionario con los nombres de las columnas
    input_df = pd.DataFrame([data])
    
    prediction = heart_disease_model.predict(input_df)[0]
    probabilities = heart_disease_model.predict_proba(input_df)[0].tolist()

    return jsonify({
        "prediction": int(prediction),
        "probabilities": probabilities
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)