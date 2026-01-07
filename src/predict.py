import joblib
import numpy as np
import librosa
import os

MODEL_PATH = r"C:\grammer_scoring_engine\models\grammar_scoring_model.pkl"
FEATURES_PATH = r"C:\grammer_scoring_engine\models\feature_columns.pkl"

def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=16000)

        features = [
            np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13), axis=1),
        ]

        return features[0]

    except Exception as e:
        print("ERROR loading audio:", e)
        return None


def predict_score(audio_path):
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)

    feats = extract_features(audio_path)
    if feats is None:
        return None

    feats = feats.reshape(1, -1)

    score = model.predict(feats)[0]
    return round(float(score), 2)


if __name__ == "__main__":
    test_audio = r"C:\grammer_scoring_engine\data\raw\audios\test\audio_1.wav"

    if not os.path.exists(test_audio):
        print("Audio file not found")
    else:
        result = predict_score(test_audio)
        print("Predicted Grammar Score:", result)