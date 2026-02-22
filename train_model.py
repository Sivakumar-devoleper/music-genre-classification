import os
print("Training started")

import librosa
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

DATASET_PATH = "dataset"

X = []
y = []

# ---------------------------
# Feature Extraction Function
# ---------------------------
def extract_features(y_audio, sr):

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

    return features


# ---------------------------
# Segment Extraction
# ---------------------------
print("Extracting segmented features...")

SEGMENT_DURATION = 3  # seconds
SAMPLES_PER_TRACK = 10  # 30s / 3s

for genre in os.listdir(DATASET_PATH):
    genre_path = os.path.join(DATASET_PATH, genre)

    if not os.path.isdir(genre_path):
        continue

    for file in os.listdir(genre_path):
        if file.lower().endswith((".wav", ".mp3")):

            file_path = os.path.join(genre_path, file)

            try:
                y_audio, sr = librosa.load(file_path, duration=30)

                samples_per_segment = int(sr * SEGMENT_DURATION)

                for s in range(SAMPLES_PER_TRACK):
                    start = samples_per_segment * s
                    end = start + samples_per_segment

                    segment = y_audio[start:end]

                    if len(segment) == samples_per_segment:
                        features = extract_features(segment, sr)
                        X.append(features)
                        y.append(genre)

            except Exception as e:
                print("Error:", file_path)

print("Feature extraction done")
print("Total samples:", len(X))

X = np.array(X)
y = np.array(y)

# ---------------------------
# Encode Labels
# ---------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# ---------------------------
# SVM Model with Scaling
# ---------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=10, gamma="scale"))
])

# ---------------------------
# Cross Validation
# ---------------------------
print("Performing 5-Fold Cross Validation...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y_encoded, cv=skf, scoring='accuracy')

print("Cross Validation Accuracies:", cv_scores)
print("Mean CV Accuracy:", round(np.mean(cv_scores) * 100, 2), "%")
print("Std Deviation:", round(np.std(cv_scores) * 100, 2), "%")

# ---------------------------
# Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Training Final Model...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# ---------------------------
# Save Model
# ---------------------------
joblib.dump(model, "genre_model.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("💾 Model files saved successfully")
