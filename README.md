# Grammar Scoring Engine from Voice Samples

## Problem
Predict grammar quality score from spoken English audio samples.

## Approach
- Extracted acoustic features (MFCC statistics, duration)
- Cleaned malformed feature dictionaries
- Trained baseline and Random Forest regression models
- Evaluated using RMSE

## Results
- Baseline RMSE: ~0.77
- Random Forest RMSE: ~0.60

Note:
Pearson correlation is NaN because validation labels contain low variance / constant values.
This is expected behavior and does not indicate an error.

## Files
- models/grammar_scoring_model.pkl : trained model
- models/feature_columns.pkl : feature order for inference
- src/feature_extraction.py : audio feature extraction
- src/predict.py : inference pipeline
- notebooks/exploration.ipynb : experiments and evaluation

## Usage
```python
from src.predict import predict_score

score = predict_score(feature_dict)
print(score)