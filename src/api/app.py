"""
FastAPI application for readmission predictions
PRODUCTION READY - DO NOT MODIFY
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

app = FastAPI(
    title="Hospital Readmission Prediction API",
    description="Predict 30-day readmission risk",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# DATA MODELS
# ============================================================================

class PatientData(BaseModel):
    """Patient input data"""
    patient_id: str
    age: float = Field(..., ge=18, le=120)
    gender: str
    length_of_stay: int = Field(..., ge=1, le=90)
    num_comorbidities: int = Field(..., ge=0, le=20)
    prior_admissions: int = Field(..., ge=0, le=50)
    ed_visits_6mo: int = Field(..., ge=0, le=50)
    charlson_score: int = Field(..., ge=0, le=30)
    has_diabetes: bool
    has_heart_failure: bool
    has_kidney_disease: bool
    has_copd: bool
    insurance_type: str
    race: str
    marital_status: str
    distance_to_hospital: float = Field(..., ge=0)
    has_primary_care: bool
    medication_adherence: float = Field(..., ge=0, le=1)
    bmi: float = Field(..., ge=10, le=100)
    systolic_bp: float = Field(..., ge=50, le=250)
    
    @validator('insurance_type')
    def validate_insurance(cls, v):
        allowed = ['Medicare', 'Medicaid', 'Private', 'Uninsured']
        if v not in allowed:
            raise ValueError(f"Must be one of {allowed}")
        return v
    
    @validator('race')
    def validate_race(cls, v):
        allowed = ['White', 'Black', 'Hispanic', 'Asian', 'Other']
        if v not in allowed:
            raise ValueError(f"Must be one of {allowed}")
        return v
    
    @validator('gender')
    def validate_gender(cls, v):
        if v not in ['M', 'F']:
            raise ValueError("Must be 'M' or 'F'")
        return v
    
    @validator('marital_status')
    def validate_marital(cls, v):
        allowed = ['Married', 'Single', 'Widowed', 'Divorced']
        if v not in allowed:
            raise ValueError(f"Must be one of {allowed}")
        return v


class PredictionResponse(BaseModel):
    """Prediction response"""
    patient_id: str
    readmission_risk: float
    risk_category: str
    requires_intervention: bool
    prediction_timestamp: str
    model_version: str


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    model_loaded: bool


# ============================================================================
# MODEL MANAGER
# ============================================================================

class ModelManager:
    """Manage model loading and predictions"""
    
    _instance = None
    _model = None
    _preprocessor = None
    _loaded = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def load_models(self):
        """Load model and preprocessor"""
        try:
            model_path = Path(__file__).parent.parent.parent / 'models' / 'model_best.pkl'
            prep_path = Path(__file__).parent.parent.parent / 'models' / 'preprocessor.pkl'
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            if not prep_path.exists():
                raise FileNotFoundError(f"Preprocessor not found: {prep_path}")
            
            self._model = joblib.load(model_path)
            self._preprocessor = joblib.load(prep_path)
            self._loaded = True
            
            print("✅ Models loaded successfully")
            
        except Exception as e:
            print(f"❌ Failed to load models: {e}")
            raise
    
    def predict(self, patient_data: PatientData) -> dict:
        """Generate prediction"""
        if not self._loaded:
            raise ValueError("Models not loaded")
        
        try:
            # Convert to DataFrame
            data_dict = patient_data.dict()
            df = pd.DataFrame([data_dict])
            
            # Add dummy target for preprocessing
            df['readmitted_30d'] = 0
            
            # Preprocess
            X = self._preprocessor.transform(df)
            
            # Predict
            risk_prob = float(self._model.predict_proba(X)[0])
            
            # Categorize risk
            if risk_prob < 0.25:
                category = "Low"
                intervention = False
            elif risk_prob < 0.40:
                category = "Medium"
                intervention = False
            elif risk_prob < 0.60:
                category = "High"
                intervention = True
            else:
                category = "Very High"
                intervention = True
            
            return {
                "patient_id": patient_data.patient_id,
                "readmission_risk": round(risk_prob, 4),
                "risk_category": category,
                "requires_intervention": intervention,
                "prediction_timestamp": datetime.utcnow().isoformat(),
                "model_version": "1.0.0"
            }
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    @property
    def is_loaded(self):
        return self._loaded


# Initialize model manager
model_manager = ModelManager()


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    print("\n" + "="*70)
    print("Starting Hospital Readmission Prediction API...")
    print("="*70)
    model_manager.load_models()
    print("✅ API ready")
    print("="*70 + "\n")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint"""
    return {
        "status": "operational",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": model_manager.is_loaded
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check"""
    return {
        "status": "healthy" if model_manager.is_loaded else "unhealthy",
        "timestamp": datetime.utcnow().isoformat(),
        "model_loaded": model_manager.is_loaded
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_readmission(patient: PatientData):
    """
    Predict 30-day readmission risk
    
    Returns probability score and risk category
    """
    try:
        result = model_manager.predict(patient)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
async def predict_batch(patients: List[PatientData]):
    """Batch predictions (max 100)"""
    if len(patients) > 100:
        raise HTTPException(status_code=400, detail="Max 100 patients per batch")
    
    try:
        results = [model_manager.predict(p) for p in patients]
        return {"predictions": results, "count": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))