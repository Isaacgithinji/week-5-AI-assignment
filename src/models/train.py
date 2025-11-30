
"""
Model training module
PRODUCTION READY - DO NOT MODIFY
"""
from sklearn.linear_model import LogisticRegression
try:
    from xgboost import XGBClassifier
except Exception:
    # Fallback when xgboost is not installed: provide a compatible wrapper around sklearn's GradientBoostingClassifier
    from sklearn.ensemble import GradientBoostingClassifier
    import warnings as _warnings
    _warnings.warn("xgboost not installed; using GradientBoostingClassifier fallback for XGBClassifier")
    class XGBClassifier:
        def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=None, random_state=None, eval_metric=None, use_label_encoder=None, **kwargs):
            # Map common xgboost params to GradientBoostingClassifier params where possible
            self._model = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, random_state=random_state)
        def fit(self, X, y, **fit_kwargs):
            return self._model.fit(X, y)
        def predict_proba(self, X):
            return self._model.predict_proba(X)
        @property
        def feature_importances_(self):
            return self._model.feature_importances_
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class ReadmissionPredictor:
    """Readmission prediction model"""
    
    def __init__(self, model_type='logistic'):
        self.model_type = model_type
        self.model = self._initialize_model(model_type)
        self.is_fitted = False
        self.cv_scores = None
        
    def _initialize_model(self, model_type):
        """Initialize model"""
        models = {
            'logistic': LogisticRegression(
                C=1.0,
                penalty='l2',
                max_iter=1000,
                random_state=42,
                class_weight='balanced',
                solver='lbfgs'
            ),
            'xgboost': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=5.67,
                random_state=42,
                eval_metric='logloss',
                use_label_encoder=False
            )
        }
        
        if model_type not in models:
            raise ValueError(f"Model type must be one of {list(models.keys())}")
        
        return models[model_type]
    
    def train(self, X_train, y_train, cv_folds=5):
        """Train model with cross-validation"""
        print(f"\nTraining {self.model_type} model...")
        print(f"  Training samples: {len(X_train):,}")
        print(f"  Positive class: {y_train.mean():.1%}")
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        self.cv_scores = cross_val_score(
            self.model, X_train, y_train,
            cv=cv, scoring='roc_auc', n_jobs=-1
        )
        
        print(f"  CV AUC: {self.cv_scores.mean():.4f} (+/- {self.cv_scores.std():.4f})")
        
        # Train on full set
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        # Training AUC
        train_pred = self.model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, train_pred)
        print(f"  Training AUC: {train_auc:.4f}")
        print("✅ Training complete")
        
        return self.cv_scores
    
    def evaluate(self, X_test, y_test, threshold=0.3):
        """Evaluate on test set"""
        if not self.is_fitted:
            raise ValueError("Model must be trained first")
        
        # Predictions
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        # Print results
        print(f"\n{'='*70}")
        print(f"EVALUATION: {self.model_type.upper()}")
        print(f"{'='*70}")
        print(f"Test AUC: {auc:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"                Predicted: No   Predicted: Yes")
        print(f"Actual: No      {tn:<15} {fp}")
        print(f"Actual: Yes     {fn:<15} {tp}")
        print(f"\nMetrics (threshold={threshold}):")
        print(f"  Precision:    {precision:.3f}")
        print(f"  Recall:       {recall:.3f}")
        print(f"  Specificity:  {specificity:.3f}")
        print(f"  F1-Score:     {f1:.3f}")
        print(f"{'='*70}\n")
        
        return {
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1': f1,
            'confusion_matrix': cm
        }
    
    def predict_proba(self, X):
        """Get probability predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be trained first")
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self, feature_names, top_n=15):
        """Get feature importance"""
        if not self.is_fitted:
            raise ValueError("Model must be trained first")
        
        if self.model_type == 'logistic':
            importance = np.abs(self.model.coef_[0])
        elif self.model_type == 'xgboost':
            importance = self.model.feature_importances_
        else:
            return None
        
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_imp.head(top_n)
    
    def save(self, path):
        """Save model"""
        if not self.is_fitted:
            raise ValueError("Cannot save untrained model")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"✅ Saved model: {path}")
    
    @staticmethod
    def load(path):
        """Load model"""
        return joblib.load(path)