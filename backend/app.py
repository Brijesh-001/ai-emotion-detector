from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from fer import FER

app = Flask(__name__)
CORS(app)

detector = FER()

@app.route("/detect", methods=["POST"])
def detect_emotion():
    file = request.files["image"].read()
    npimg = np.frombuffer(file, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    result = detector.detect_emotions(img)

    if result:
        emotions = result[0]["emotions"]
        top_emotion = max(emotions, key=emotions.get)
        confidence = emotions[top_emotion]

        return jsonify({
            "emotion": top_emotion,
            "confidence": float(confidence)
        })

    return jsonify({"emotion": "No face", "confidence": 0})

if __name__ == "__main__":
    app.run(debug=True)
