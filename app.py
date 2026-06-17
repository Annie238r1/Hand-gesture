from __future__ import division, print_function
# coding=utf-8
import sys
import os
import glob
import re
import numpy as np

import argparse
import io
import os
from PIL import Image
import cv2
from torchvision.models import detection
import torch
from torchvision import models
from flask import Flask, render_template, request, redirect, Response, jsonify
import pandas as pd
import pickle
import sqlite3
import random
from werkzeug.utils import secure_filename
import pathlib
import speech_recognition as sr
import string
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads/'
ALLOWED_EXTENSIONS = set(['png', 'jpg', 'jpeg'])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/index1')
def index1():
    return render_template('index1.html')

model = torch.hub.load("ultralytics/yolov5", "custom", path="best.pt", force_reload=True)

model.eval()
model.conf = 0.5
model.iou = 0.45

from io import BytesIO
import pygame
from gtts import gTTS
import tempfile

pygame.mixer.init()

last_detected_letter = None

def pronounce_letter(letter):
    global last_detected_letter
    if letter != last_detected_letter:
        last_detected_letter = letter
        tts = gTTS(text=letter, lang='en')

        fd, temp_audio_path = tempfile.mkstemp(suffix=".mp3", text=False)
        os.close(fd)

        tts.save(temp_audio_path)
        pygame.mixer.music.load(temp_audio_path)
        pygame.mixer.music.play()

def gen():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        success, frame = cap.read()
        if not success:
            continue

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        results = model(img, size=415)

        img_result = np.squeeze(results.render())
        img_BGR = cv2.cvtColor(img_result, cv2.COLOR_RGB2BGR)

        if len(results.pred[0]) > 0:
            detected_letter = results.names[int(results.pred[0][0][-1])]
            print("Detected Letter:", detected_letter)
            pronounce_letter(detected_letter)

        frame = cv2.imencode('.jpg', img_BGR)[1].tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video')
def video():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/predict1", methods=["GET", "POST"])
def predict1():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]

        if not file:
            return

        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))

        results = model(img, size=415)
        results.render()

        for img in results.render():
            img_base64 = Image.fromarray(img)
            img_base64.save("static/image0.jpg", format="JPEG")

        return redirect("static/image0.jpg")

    return render_template("index1.html")

def process_speech():
    r = sr.Recognizer()

    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
        print("Recording....")
        audio = r.listen(source)

        try:
            detected_text = r.recognize_google(audio).lower()
            print('You Said:', detected_text)

            for c in string.punctuation:
                detected_text = detected_text.replace(c, "")

            if detected_text in ['goodbye', 'good bye', 'bye']:
                return "Goodbye"

            return detected_text

        except:
            return "Could not recognize speech."

def get_sign_images(text):
    images = []
    for char in text:
        if char in string.ascii_lowercase:
            img_path = f'static/letters/{char}.jpg'
            if os.path.exists(img_path):
                images.append(img_path)

    return images

@app.route('/speech-to-sign', methods=['GET', 'POST'])
def speech_to_sign():

    if request.method == 'POST':
        detected_text = process_speech()
        sign_images = get_sign_images(detected_text)

        return jsonify({
            "text": detected_text,
            "images": sign_images
        })

    return render_template("index2.html")

if __name__ == '__main__':
    app.run(debug=False)