import librosa
import numpy as np

def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=None)

        features = {}

        # 1. Duration
        features["duration"] = librosa.get_duration(y=y, sr=sr)

        # 2. MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for i in range(13):
            features[f"mfcc_{i}_mean"] = mfcc[i].mean()
            features[f"mfcc_{i}_std"] = mfcc[i].std()

        # 3. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features["zcr_mean"] = zcr.mean()

        # 4. RMS Energy
        rms = librosa.feature.rms(y=y)
        features["rms_mean"] = rms.mean()

        return features

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None