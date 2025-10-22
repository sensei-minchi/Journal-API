from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf  # use joblib/pickle if sklearn
import nltk.tokenize
from keras.preprocessing.sequence import pad_sequences
from keras.models import load_model
import pickle
from fastapi import FastAPI


model = load_model("static/model/journal_track.keras")
with open("static/tokenizer-data/tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)


app = FastAPI()
CORS(app)  # enable CORS for all routes



@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()  # expects JSON
        inp = data['message']

        processed = pad_sequences(tokenizer.texts_to_sequences([inp]), 200)
        prediction = model.predict(processed)
        return jsonify({
            'success': True,
            'prediction': prediction.tolist()
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)
