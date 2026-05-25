from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load saved model, scaler, and columns
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

@app.route('/')
def home():
    return render_template('index.html')  # Loads your webpage

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Get values from user input
    size = data['size']
    bedrooms = data['bedrooms']
    bathrooms = data['bathrooms']
    age = data['age']
    parking = data['parking']
    locality = data['locality']

    # Create input in correct order
    input_row = [0] * len(columns)
    input_map = {
        'Size': size,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age': age,
        'Parking': parking,
        f'Locality_{locality}': 1
    }

    for key, value in input_map.items():
        if key in columns:
            input_row[columns.index(key)] = value

    df_input = pd.DataFrame([input_row], columns=columns)
    scaled = scaler.transform(df_input)
    price = model.predict(scaled)[0]

    return jsonify({'price': round(price, 2)})

if __name__ == '__main__':
    app.run(debug=True)
