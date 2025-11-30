"""
Test API functionality
Run: python test_api.py
"""
import requests
import json
import time


def test_api():
    """Test all API endpoints"""
    
    base_url = "http://localhost:8000"
    
    print("\n" + "="*70)
    print("API TESTING SUITE")
    print("="*70 + "\n")
    
    # Test 1: Health Check
    print("Test 1: Health Check")
    print("-" * 70)
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        assert response.status_code == 200, "Health check failed"
        assert response.json()['status'] == 'healthy', "API not healthy"
        print("✅ PASSED\n")
    except Exception as e:
        print(f"❌ FAILED: {e}\n")
        return
    
    # Test 2: Single Prediction
    print("Test 2: Single Prediction")
    print("-" * 70)
    
    patient_data = {
        "patient_id": "TEST001",
        "age": 72,
        "gender": "F",
        "length_of_stay": 5,
        "num_comorbidities": 4,
        "prior_admissions": 2,
        "ed_visits_6mo": 3,
        "charlson_score": 6,
        "has_diabetes": True,
        "has_heart_failure": False,
        "has_kidney_disease": True,
        "has_copd": False,
        "insurance_type": "Medicare",
        "race": "White",
        "marital_status": "Widowed",
        "distance_to_hospital": 15.5,
        "has_primary_care": True,
        "medication_adherence": 0.75,
        "bmi": 28.5,
        "systolic_bp": 145.0
    }
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json=patient_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        assert response.status_code == 200, "Prediction failed"
        result = response.json()
        assert 'readmission_risk' in result, "Missing readmission_risk"
        assert 0 <= result['readmission_risk'] <= 1, "Invalid risk value"
        assert result['risk_category'] in ['Low', 'Medium', 'High', 'Very High']
        print("✅ PASSED\n")
    except Exception as e:
        print(f"❌ FAILED: {e}\n")
        return
    
    # Test 3: Invalid Input
    print("Test 3: Invalid Input (should fail)")
    print("-" * 70)
    
    invalid_data = patient_data.copy()
    invalid_data['age'] = 150  # Invalid age
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json=invalid_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        assert response.status_code == 422, "Should reject invalid input"
        print("✅ PASSED (correctly rejected invalid input)\n")
    except Exception as e:
        print(f"❌ FAILED: {e}\n")
    
    # Test 4: Batch Prediction
    print("Test 4: Batch Prediction")
    print("-" * 70)
    
    batch_data = [patient_data.copy() for _ in range(3)]
    for i, data in enumerate(batch_data):
        data['patient_id'] = f"TEST00{i+1}"
    
    try:
        response = requests.post(
            f"{base_url}/predict/batch",
            json=batch_data,
            headers={"Content-Type": "application/json"}
        )
        print(f"Status Code: {response.status_code}")
        result = response.json()
        print(f"Processed: {result['count']} patients")
        assert response.status_code == 200, "Batch prediction failed"
        assert result['count'] == 3, "Wrong number of predictions"
        print("✅ PASSED\n")
    except Exception as e:
        print(f"❌ FAILED: {e}\n")
        return
    
    # Summary
    print("="*70)
    print("✅ ALL TESTS PASSED")
    print("API is working correctly!")
    print("="*70 + "\n")


if __name__ == '__main__':
    print("\nMake sure API is running on http://localhost:8000")
    print("Start it with: cd src && python -m uvicorn api.app:app --reload\n")
    
    time.sleep(2)
    test_api()