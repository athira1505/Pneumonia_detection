from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

model = tf.keras.models.load_model("model/pneumonia_model.h5")

IMG_SIZE = 224


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    filepath = "static/uploaded_image.jpg"
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))
    img = img/255.0
    img = np.reshape(img,(1,IMG_SIZE,IMG_SIZE,3))

    prediction = model.predict(img)

    confidence = float(prediction[0][0])

    if confidence > 0.5:
      result = "PNEUMONIA DETECTED"
      confidence = confidence * 100
    else:
       result = "NORMAL"
       confidence = (1 - confidence) * 100

    return render_template("index.html",
                       prediction=result,
                       confidence=round(confidence,2),
                       image_path=filepath)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)