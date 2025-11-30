"""
Data preprocessing pipeline
PRODUCTION READY - DO NOT MODIFY
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Complete preprocessing pipeline"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer_numerical = SimpleImputer(strategy='median')
        self.imputer_categorical = SimpleImputer(strategy='most_frequent')
        self.feature_names = None
        self.is_fitted = False
        
    def fit_transform(self, df):
        """Fit and transform training data"""
        print("Preprocessing data...")
        df = df.copy()
        
        # Extract target
        if 'readmitted_30d' not in df.columns:
            raise ValueError("Target variable 'readmitted_30d' not found")
        
        y = df['readmitted_30d']
        X = df.drop(['patient_id', 'readmitted_30d'], axis=1, errors='ignore')
        
        # Separate column types
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        print(f"  Numerical features: {len(numerical_cols)}")
        print(f"  Categorical features: {len(categorical_cols)}")
        
        # Handle missing values
        if numerical_cols:
            X[numerical_cols] = self.imputer_numerical.fit_transform(X[numerical_cols])
        
        if categorical_cols:
            X[categorical_cols] = self.imputer_categorical.fit_transform(X[categorical_cols])
        
        # Encode categorical
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
        
        # Engineer features
        X = self._engineer_features(X)
        
        # Store names
        self.feature_names = X.columns.tolist()
        
        # Scale
        X_scaled = self.scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
        
        self.is_fitted = True
        print(f"  Final shape: {X.shape}")
        print("✅ Preprocessing complete")
        
        return X, y
    
    def transform(self, df):
        """Transform new data"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first")
        
        df = df.copy()
        X = df.drop(['patient_id', 'readmitted_30d'], axis=1, errors='ignore')
        
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        
        # Handle missing
        if numerical_cols:
            X[numerical_cols] = self.imputer_numerical.transform(X[numerical_cols])
        
        if categorical_cols:
            X[categorical_cols] = self.imputer_categorical.transform(X[categorical_cols])
        
        # Encode
        for col in categorical_cols:
            if col in self.label_encoders:
                le = self.label_encoders[col]
                X[col] = X[col].astype(str).map(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        # Engineer
        X = self._engineer_features(X)
        
        # Ensure same columns
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        
        X = X[self.feature_names]
        
        # Scale
        X_scaled = self.scaler.transform(X)
        X = pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)
        
        return X
    
    def _engineer_features(self, X):
        """Create new features"""
        X = X.copy()
        
        # Interactions
        if 'age' in X.columns and 'num_comorbidities' in X.columns:
            X['age_x_comorbidities'] = X['age'] * X['num_comorbidities']
        
        if 'charlson_score' in X.columns and 'prior_admissions' in X.columns:
            X['risk_score'] = X['charlson_score'] * (1 + X['prior_admissions'])
        
        # Utilization
        if 'ed_visits_6mo' in X.columns and 'prior_admissions' in X.columns:
            X['utilization_burden'] = X['ed_visits_6mo'] + (X['prior_admissions'] * 2)
        
        # Binary flags
        if 'age' in X.columns:
            X['elderly'] = (X['age'] > 75).astype(int)
        
        if 'length_of_stay' in X.columns:
            X['long_stay'] = (X['length_of_stay'] > 7).astype(int)
        
        if 'num_comorbidities' in X.columns:
            X['high_comorbidity'] = (X['num_comorbidities'] >= 4).astype(int)
        
        if 'medication_adherence' in X.columns:
            X['poor_adherence'] = (X['medication_adherence'] < 0.6).astype(int)
        
        return X
    
    def save(self, path):
        """Save preprocessor"""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"✅ Saved preprocessor: {path}")
    
    @staticmethod
    def load(path):
        """Load preprocessor"""
        return joblib.load(path)