# ==================================
# FINAL POLISHED BACKEND: app.py
# ==================================
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load the trained model
model = joblib.load("outputs/classical_svc.joblib")
print("✅ Polished model loaded successfully!")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        feature1 = float(data['feature1'])
        feature2 = float(data['feature2'])

        # Create the full 30-feature array for the model
        features = np.zeros(30)
        features[0] = feature1
        features[1] = feature2
        features_to_predict = features.reshape(1, -1)

        # Make prediction and get probability
        prediction = model.predict(features_to_predict)
        # Get the confidence score for the predicted class
        confidence = np.max(model.predict_proba(features_to_predict))

        result = int(prediction[0])
        
        # Send back prediction and confidence
        return jsonify({
            'prediction': result,
            'confidence': round(float(confidence) * 100, 2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(port=5000)