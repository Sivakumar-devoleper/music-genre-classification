print("🔥 THIS IS THE CORRECT APP FILE RUNNING")


from flask import Flask, request, render_template
import librosa
import numpy as np
import joblib
import os

app = Flask(__name__)

# -----------------------------
# Load Model
# -----------------------------
try:
    model = joblib.load("genre_model.pkl")
    encoder = joblib.load("label_encoder.pkl")
    print("✅ Model loaded successfully")
    print("🔢 Model expects feature count:", model.n_features_in_)
except Exception as e:
    print("❌ Model loading failed:", e)
    model = None


# -----------------------------
# Feature Extraction
# MUST MATCH TRAINING SCRIPT EXACTLY
# -----------------------------
def extract_features(file_path):
    y_audio, sr = librosa.load(file_path, duration=30, mono=True)

    mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_var = np.var(mfcc, axis=1)

    chroma = librosa.feature.chroma_stft(y=y_audio, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    centroid = np.mean(librosa.feature.spectral_centroid(y=y_audio, sr=sr))
    bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y_audio, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y_audio, sr=sr))

    contrast = librosa.feature.spectral_contrast(y=y_audio, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)

    zcr = np.mean(librosa.feature.zero_crossing_rate(y_audio))

    tempo, _ = librosa.beat.beat_track(y=y_audio, sr=sr)

    features = np.hstack([
        mfcc_mean,
        mfcc_var,
        chroma_mean,
        centroid,
        bandwidth,
        rolloff,
        contrast_mean,
        zcr,
        tempo
    ])

    return features.reshape(1, -1)


# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    print("\n=== NEW REQUEST ===")

    try:
        if model is None:
            return {"error": "Model not loaded"}, 500

        print("Request files:", request.files)

        # 🔥 FIXED HERE
        file = request.files.get("song")

        if file is None:
            print("File is None")
            return {"error": "No file received"}, 400

        os.makedirs("uploads", exist_ok=True)

        file_path = os.path.join("uploads", file.filename)
        file.save(file_path)

        print("File saved:", file_path)

        features = extract_features(file_path)

        print("Feature shape:", features.shape)
        print("Model expects:", model.n_features_in_)

        prediction = model.predict(features)
        genre = encoder.inverse_transform(prediction)

        print("Predicted:", genre[0])

        return {"genre": genre[0]}

    except Exception as e:
        print("FULL ERROR:", e)
        return {"error": str(e)}, 500




if __name__ == "__main__":
    app.run(debug=True)
# -----------------------------