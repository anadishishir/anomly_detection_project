from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

 
app = FastAPI(title="Hybrid Fraud Detection System", version="1.0")

 
try:
    artifacts = joblib.load('fraud_model_v1.pkl')
    scaler = artifacts['scaler']
    model = artifacts['model']
    feature_names = artifacts['features']
    print("✅ Model Artifacts Loaded Successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")

 
class TransactionData(BaseModel):
     
    features: list 

@app.get("/")
def health_check():
    return {"status": "Online", "model": "XGBoost-Hybrid-v1"}

@app.post("/predict")
def predict(data: TransactionData):
    try:
         
        input_df = pd.DataFrame([data.features], columns=feature_names)
        
         
        scaled_input = scaler.transform(input_df)
        
         
        prediction = int(model.predict(scaled_input)[0])
        probability = float(model.predict_proba(scaled_input)[0][1])
        
        return {
            "is_fraud": bool(prediction),
            "confidence_score": round(probability, 4),
            "action": "BLOCK/REVIEW" if prediction == 1 else "ALLOW"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction Error: {str(e)}")