"""
Generate synthetic hospital readmission data
PRODUCTION READY - DO NOT MODIFY
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys


def generate_synthetic_data(n_samples=5000, seed=42):
    """Generate realistic synthetic patient data"""
    np.random.seed(seed)
    
    print(f"Generating {n_samples} patient records...")
    
    # Base demographics
    data = {
        'patient_id': [f'P{i:06d}' for i in range(n_samples)],
        'age': np.random.normal(65, 15, n_samples).clip(18, 100),
        'gender': np.random.choice(['M', 'F'], n_samples),
        'length_of_stay': np.random.poisson(5, n_samples).clip(1, 30),
        'num_comorbidities': np.random.poisson(3, n_samples).clip(0, 10),
        'prior_admissions': np.random.poisson(1, n_samples).clip(0, 10),
        'ed_visits_6mo': np.random.poisson(2, n_samples).clip(0, 15),
        'charlson_score': np.random.randint(0, 15, n_samples),
        
        # Conditions
        'has_diabetes': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'has_heart_failure': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'has_kidney_disease': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'has_copd': np.random.choice([0, 1], n_samples, p=[0.75, 0.25]),
        
        # Social factors
        'insurance_type': np.random.choice(
            ['Medicare', 'Medicaid', 'Private', 'Uninsured'], 
            n_samples, p=[0.45, 0.25, 0.25, 0.05]
        ),
        'race': np.random.choice(
            ['White', 'Black', 'Hispanic', 'Asian', 'Other'], 
            n_samples, p=[0.6, 0.15, 0.15, 0.07, 0.03]
        ),
        'marital_status': np.random.choice(
            ['Married', 'Single', 'Widowed', 'Divorced'],
            n_samples, p=[0.5, 0.2, 0.2, 0.1]
        ),
        
        # Access to care
        'distance_to_hospital': np.random.gamma(2, 10, n_samples),
        'has_primary_care': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'medication_adherence': np.random.beta(5, 2, n_samples),
        
        # Clinical measures
        'bmi': np.random.normal(28, 6, n_samples).clip(15, 50),
        'systolic_bp': np.random.normal(135, 20, n_samples).clip(90, 200),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate realistic readmission probability
    readmit_prob = 0.10
    readmit_prob += (df['num_comorbidities'] * 0.02)
    readmit_prob += (df['prior_admissions'] * 0.025)
    readmit_prob += (df['ed_visits_6mo'] * 0.015)
    readmit_prob += (df['charlson_score'] * 0.01)
    readmit_prob += (df['has_diabetes'] * 0.03)
    readmit_prob += (df['has_heart_failure'] * 0.05)
    readmit_prob += (df['has_kidney_disease'] * 0.04)
    readmit_prob += ((df['age'] > 75).astype(int) * 0.03)
    readmit_prob += ((df['insurance_type'] == 'Uninsured') * 0.04)
    readmit_prob -= (df['medication_adherence'] * 0.1)
    readmit_prob -= (df['has_primary_care'] * 0.02)
    readmit_prob = readmit_prob.clip(0.05, 0.50)
    
    df['readmitted_30d'] = np.random.binomial(1, readmit_prob)
    
    return df


def main():
    """Main execution"""
    try:
        # Create directories
        Path('data/raw').mkdir(parents=True, exist_ok=True)
        Path('data/processed').mkdir(parents=True, exist_ok=True)
        
        # Generate data
        df = generate_synthetic_data(n_samples=5000)
        
        # Save
        output_path = 'data/raw/patient_data.csv'
        df.to_csv(output_path, index=False)
        
        print(f"\n{'='*60}")
        print("✅ DATA GENERATION SUCCESSFUL")
        print(f"{'='*60}")
        print(f"Output: {output_path}")
        print(f"Total patients: {len(df):,}")
        print(f"Readmission rate: {df['readmitted_30d'].mean():.1%}")
        print(f"Features: {len(df.columns)}")
        print(f"\nSample stats:")
        print(f"  Avg age: {df['age'].mean():.1f} years")
        print(f"  Diabetes: {df['has_diabetes'].mean():.1%}")
        print(f"  Heart failure: {df['has_heart_failure'].mean():.1%}")
        print(f"{'='*60}\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        return 1


if __name__ == '__main__':
    sys.exit(main())