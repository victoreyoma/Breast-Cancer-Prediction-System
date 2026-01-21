# app.py

from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Paths to model and scaler
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'breast_cancer_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')

# Load Model and Scaler
try:
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    print("Error: Model or Scaler file not found. Run model_development.py first.")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = None
    result_class = ""

    if request.method == 'POST':
        try:
            # Get input values
            radius = float(request.form['radius'])
            texture = float(request.form['texture'])
            perimeter = float(request.form['perimeter'])
            area = float(request.form['area'])
            smoothness = float(request.form['smoothness'])

            # Prepare data
            input_data = np.array([[radius, texture, perimeter, area, smoothness]])

            # Scale data using the loaded scaler (Crucial step!)
            input_scaled = scaler.transform(input_data)

            # Predict
            prediction = model.predict(input_scaled)[0]

            if prediction == 1:
                prediction_text = "MALIGNANT"
                result_class = "malignant"
            else:
                prediction_text = "BENIGN"
                result_class = "benign"
        
        except Exception as e:
            prediction_text = f"Error: {e}"

    return render_template('index.html', prediction=prediction_text, result_class=result_class)

if __name__ == '__main__':
    app.run(debug=True)