"""
Main training script
Run: python train_model.py
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.preprocessing import DataPreprocessor
from src.models.train import ReadmissionPredictor
from src.evaluation.fairness import evaluate_fairness


def main():
    """Main training pipeline"""
    
    print("\n" + "="*70)
    print("HOSPITAL READMISSION PREDICTION - MODEL TRAINING")
    print("="*70 + "\n")
    
    # Create directories
    Path('models').mkdir(exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    
    try:
        # Load data
        print("Loading data...")
        data_path = 'data/raw/patient_data.csv'
        
        if not Path(data_path).exists():
            print(f"\n❌ ERROR: Data file not found: {data_path}")
            print("Please run: python src/data/generate_data.py")
            return 1
        
        df = pd.read_csv(data_path)
        print(f"✅ Loaded {len(df):,} records")
        print(f"   Readmission rate: {df['readmitted_30d'].mean():.1%}")
        
        # Preprocessing
        print("\nPreprocessing...")
        preprocessor = DataPreprocessor()
        X, y = preprocessor.fit_transform(df)
        preprocessor.save('models/preprocessor.pkl')
        
        # Train-test split
        print("\nSplitting data...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        df_test = df.iloc[X_test.index]
        
        print(f"  Training: {len(X_train):,} samples")
        print(f"  Test: {len(X_test):,} samples")
        
        # Train models
        results = {}
        
        for model_type in ['logistic', 'xgboost']:
            print(f"\n{'-'*70}")
            model = ReadmissionPredictor(model_type=model_type)
            model.train(X_train, y_train)
            metrics = model.evaluate(X_test, y_test, threshold=0.3)
            model.save(f'models/model_{model_type}.pkl')
            results[model_type] = {'model': model, 'metrics': metrics}
        
        # Select best
        best_type = max(results.items(), key=lambda x: x[1]['metrics']['auc'])[0]
        best_model = results[best_type]['model']
        best_metrics = results[best_type]['metrics']
        
        print(f"\n{'='*70}")
        print(f"🏆 BEST MODEL: {best_type.upper()}")
        print(f"{'='*70}")
        print(f"AUC: {best_metrics['auc']:.4f}")
        print(f"Precision: {best_metrics['precision']:.3f}")
        print(f"Recall: {best_metrics['recall']:.3f}")
        
        # Save best
        best_model.save('models/model_best.pkl')
        
        # Fairness evaluation
        print("\nEvaluating fairness...")
        
        for attr in ['race', 'insurance_type']:
            evaluate_fairness(best_model, X_test, y_test, df_test, attr, 0.3)
        
        # Summary
        print(f"\n{'='*70}")
        print("✅ TRAINING COMPLETE")
        print(f"{'='*70}")
        print("\nSaved files:")
        print("  - models/preprocessor.pkl")
        print("  - models/model_logistic.pkl")
        print("  - models/model_xgboost.pkl")
        print("  - models/model_best.pkl")
        print(f"\n{'='*70}\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())