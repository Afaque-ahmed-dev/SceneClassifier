
from flask import Flask, request, jsonify
from inference import load_model, predict
import os

app = Flask(__name__)
model, device = load_model()

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Scene Classifier API is running!"})

@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    file = request.files["image"]
    file_path = "temp_image.jpg"
    file.save(file_path)
    label, confidence = predict(file_path, model, device)
    os.remove(file_path)
    return jsonify({
        "prediction": label,
        "confidence": f"{confidence}%"
    })

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
