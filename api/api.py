from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# -----------------------------
# Load models and encoders
# -----------------------------
rf_clf = joblib.load("models/rf_malnutrition_model_improved.pkl")
xgb_clf = joblib.load("models/xgb_malnutrition_model_improved.pkl")
le_sex = joblib.load("models/encoder_sex_improved.pkl")
le_birth = joblib.load("models/encoder_birth_improved.pkl")
le_target = joblib.load("models/encoder_target_improved.pkl")
poly = joblib.load("models/height_to_weight_poly.pkl")
resid_std = joblib.load("models/resid_std.pkl")

features = ['sex_enc','height_cm','weight_kg','bmi','w_over_h','whz_like',
            'poverty_index','sanitation_index','meals_per_day','birth_defect_enc']

# -----------------------------
# FastAPI setup
# -----------------------------
app = FastAPI(title="Malnutrition Prediction API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with React app URL if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Input data schema
# -----------------------------
class InputData(BaseModel):
    age_months: float
    sex: str
    height_cm: float
    weight_kg: float
    poverty_index: float
    sanitation_index: float
    meals_per_day: int
    birth_defect: str
    sam_threshold: float = 0.30

# -----------------------------
# Safe label encoding function
# -----------------------------
def safe_label_transform(encoder, value, default_label=None):
    """Encode a value safely. If unseen, use default_label or first class."""
    try:
        return encoder.transform([value])[0]
    except ValueError:
        if default_label is None:
            default_label = encoder.classes_[0]
        return encoder.transform([default_label])[0]

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(data: InputData):
    try:
        # Derived features
        h_m = data.height_cm / 100.0
        bmi = round(data.weight_kg / (h_m ** 2), 2)
        w_over_h = round(data.weight_kg / data.height_cm, 4)
        pred_weight = float(poly.predict([[data.height_cm]])[0])
        whz_like = round((data.weight_kg - pred_weight) / float(resid_std), 3)

        # Safe encodings
        sex_enc = safe_label_transform(le_sex, data.sex)
        birth_enc = safe_label_transform(le_birth, data.birth_defect)

        # Construct DataFrame
        X_in = pd.DataFrame([[
            sex_enc, data.height_cm, data.weight_kg, bmi, w_over_h,
            whz_like, data.poverty_index, data.sanitation_index,
            data.meals_per_day, birth_enc
        ]], columns=features)

        # Predictions
        probs_xgb = xgb_clf.predict_proba(X_in)[0]
        probs_rf = rf_clf.predict_proba(X_in)[0]

        # Convert to Python native types
        classes = [str(c) for c in le_target.classes_]
        probs_xgb_list = [float(p) for p in probs_xgb.round(3)]
        probs_rf_list = [float(p) for p in probs_rf.round(3)]

        sam_index = classes.index('SAM')
        argmax_pred_xgb = classes[int(np.argmax(probs_xgb))]
        final_pred_xgb = 'SAM' if probs_xgb[sam_index] >= data.sam_threshold else argmax_pred_xgb
        argmax_pred_rf = str(rf_clf.predict(X_in)[0])

        return {
            "XGB_probs": dict(zip(classes, probs_xgb_list)),
            "RF_probs": dict(zip(classes, probs_rf_list)),
            "XGB_pred": final_pred_xgb,
            "RF_pred": argmax_pred_rf
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    