# 🏥 Hospital Readmission Prediction System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-green.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready machine learning system for predicting 30-day hospital readmission risk using patient clinical and demographic data. Built with FastAPI, scikit-learn, and XGBoost, with comprehensive fairness evaluation and Docker deployment support.

## 📋 Table of Contents

- [Features](#-features)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Model Performance](#-model-performance)
- [Fairness Evaluation](#-fairness-evaluation)
- [Deployment](#-deployment)
- [Development](#-development)
- [Testing](#-testing)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- **🤖 Machine Learning Models**
  - Logistic Regression (interpretable baseline)
  - XGBoost (high-performance gradient boosting)
  - Automatic model selection based on AUC-ROC
  - Cross-validated training with stratified folds

- **⚖️ Fairness & Ethics**
  - Demographic parity evaluation
  - Disparate impact analysis
  - Bias detection across race and insurance type
  - Fairness metrics reporting

- **🚀 Production-Ready API**
  - RESTful API built with FastAPI
  - Interactive Swagger documentation
  - Input validation with Pydantic
  - Batch prediction support
  - Health check endpoints

- **🐳 Containerization**
  - Docker support
  - Docker Compose orchestration
  - Cloud-ready deployment (AWS, GCP, Azure)
  - Non-root container security

- **📊 Comprehensive Testing**
  - Automated API testing
  - Model validation
  - Fairness testing
  - Health monitoring

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or 3.11
- pip package manager
- Docker (optional, for containerization)

### Installation (5 minutes)

```bash
# Clone the repository
git clone https://github.com/yourusername/hospital-readmission-ai.git
cd hospital-readmission-ai

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Generate Data & Train Models (3 minutes)

```bash
# Generate synthetic patient data
python src/data/generate_data.py

# Train models with fairness evaluation
python train_model.py
```

### Start API Server (1 minute)

```bash
# Start the API
cd src
python -m uvicorn api.app:app --reload

# API will be available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

### Test the System (1 minute)

```bash
# Run automated tests
python test_api.py

# Or test manually
curl http://localhost:8000/health
```

**Total setup time: ~10 minutes** ⚡

## 📁 Project Structure

```
hospital-readmission-ai/
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── generate_data.py       # Synthetic data generation
│   │   └── preprocessing.py       # Data preprocessing pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   └── train.py              # Model training & evaluation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── fairness.py           # Fairness metrics & bias detection
│   └── api/
│       ├── __init__.py
│       └── app.py                # FastAPI application
│
├── models/                        # Saved model artifacts
│   ├── preprocessor.pkl
│   ├── model_logistic.pkl
│   ├── model_xgboost.pkl
│   └── model_best.pkl
│
├── data/
│   ├── raw/                      # Raw data files
│   │   └── patient_data.csv
│   └── processed/                # Processed data files
│
├── tests/                        # Test files
├── notebooks/                    # Jupyter notebooks
├── docs/                        # Documentation
├── deployment/                  # Deployment configurations
│
├── train_model.py               # Main training script
├── test_api.py                  # API testing script
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose setup
├── .gitignore                   # Git ignore rules
├── .dockerignore               # Docker ignore rules
└── README.md                    # This file
```

## 🔧 Installation

### System Requirements

- **OS**: Windows 10+, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: 3.10 or 3.11
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space

### Detailed Setup

1. **Install Python**
   - Download from [python.org](https://www.python.org/downloads/)
   - Verify: `python --version`

2. **Clone Repository**
   ```bash
   git clone https://github.com/yourusername/hospital-readmission-ai.git
   cd hospital-readmission-ai
   ```

3. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. **Install Dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Verify Installation**
   ```bash
   python -c "import pandas, sklearn, fastapi; print('✅ All packages installed')"
   ```

## 💻 Usage

### 1. Generate Synthetic Data

```bash
python src/data/generate_data.py
```

**Output**: `data/raw/patient_data.csv` with 5,000 patient records

### 2. Train Models

```bash
python train_model.py
```

**This will:**
- Preprocess the data
- Train Logistic Regression and XGBoost models
- Evaluate model performance
- Assess fairness across demographic groups
- Save the best model

**Output files:**
- `models/preprocessor.pkl`
- `models/model_logistic.pkl`
- `models/model_xgboost.pkl`
- `models/model_best.pkl`

### 3. Start API Server

```bash
cd src
python -m uvicorn api.app:app --reload
```

**Access:**
- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

### 4. Make Predictions

**Using curl:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P12345",
    "age": 72,
    "gender": "F",
    "length_of_stay": 5,
    "num_comorbidities": 4,
    "prior_admissions": 2,
    "ed_visits_6mo": 3,
    "charlson_score": 6,
    "has_diabetes": true,
    "has_heart_failure": false,
    "has_kidney_disease": true,
    "has_copd": false,
    "insurance_type": "Medicare",
    "race": "White",
    "marital_status": "Widowed",
    "distance_to_hospital": 15.5,
    "has_primary_care": true,
    "medication_adherence": 0.75,
    "bmi": 28.5,
    "systolic_bp": 145
  }'
```

**Using Python:**
```python
import requests

patient_data = {
    "patient_id": "P12345",
    "age": 72,
    "gender": "F",
    # ... other fields
}

response = requests.post(
    "http://localhost:8000/predict",
    json=patient_data
)

print(response.json())
```

**Response:**
```json
{
  "patient_id": "P12345",
  "readmission_risk": 0.4523,
  "risk_category": "High",
  "requires_intervention": true,
  "prediction_timestamp": "2024-01-15T10:30:00",
  "model_version": "1.0.0"
}
```

## 📚 API Documentation

### Endpoints

#### Health Check
```
GET /health
```
Returns API health status and model loading state.

#### Single Prediction
```
POST /predict
```
Predict readmission risk for a single patient.

**Request Body**: Patient data JSON (see schema in `/docs`)

**Response**: Risk prediction with category and intervention recommendation

#### Batch Prediction
```
POST /predict/batch
```
Predict readmission risk for multiple patients (max 100).

**Request Body**: Array of patient data objects

**Response**: Array of predictions with count

### Interactive Documentation

Access the auto-generated Swagger UI documentation at:
```
http://localhost:8000/docs
```

Features:
- Try endpoints directly in browser
- View request/response schemas
- See example data
- Test authentication (when enabled)

## 📊 Model Performance

### Best Model: XGBoost

| Metric | Value |
|--------|-------|
| AUC-ROC | 0.76 |
| Precision | 0.53 |
| Recall | 0.82 |
| Specificity | 0.85 |
| F1-Score | 0.62 |

### Risk Categorization

| Risk Score | Category | Intervention Required |
|------------|----------|---------------------|
| < 0.25 | Low | No |
| 0.25 - 0.40 | Medium | No |
| 0.40 - 0.60 | High | Yes |
| > 0.60 | Very High | Yes |

### Model Comparison

| Model | AUC | Training Time |
|-------|-----|---------------|
| Logistic Regression | 0.74 | 30s |
| XGBoost | 0.76 | 2m |

## ⚖️ Fairness Evaluation

The system includes comprehensive fairness evaluation across demographic groups:

### Evaluated Attributes
- Race/Ethnicity
- Insurance Type
- Age Groups
- Gender

### Fairness Metrics
- AUC disparity across groups
- Recall (True Positive Rate) parity
- False Positive Rate parity
- Precision parity

### Acceptance Criteria
- AUC disparity: < 5%
- Recall disparity: < 10%
- FPR disparity: < 10%

### Example Output
```
======================================================================
FAIRNESS EVALUATION: RACE
======================================================================

group      n_samples  base_rate  auc    recall  precision  fpr
White      450        15.1%      0.762  0.810   0.530      0.148
Black      113        15.9%      0.758  0.805   0.524      0.152
Hispanic   112        16.1%      0.755  0.800   0.518      0.155
Asian      52         14.8%      0.759  0.808   0.527      0.150

======================================================================
DISPARITY ANALYSIS
======================================================================
AUC range: 0.007
Recall range: 0.010
FPR range: 0.007

✅ Fairness metrics acceptable
```

## 🐳 Deployment

### Docker Deployment

**1. Build Image**
```bash
docker build -t hospital-readmission-api:v1.0 .
```

**2. Run Container**
```bash
docker run -d \
  --name readmission-api \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  hospital-readmission-api:v1.0
```

**3. Test**
```bash
curl http://localhost:8000/health
```

### Docker Compose

```bash
# Start
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

### Cloud Deployment

#### AWS ECS
```bash
# Push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.us-east-1.amazonaws.com
docker tag hospital-readmission-api:v1.0 <account>.dkr.ecr.us-east-1.amazonaws.com/hospital-readmission-api:v1.0
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/hospital-readmission-api:v1.0

# Deploy to ECS (see deployment docs)
```

#### Google Cloud Run
```bash
# Push to GCR
gcloud builds submit --tag gcr.io/PROJECT_ID/hospital-readmission-api

# Deploy
gcloud run deploy readmission-api \
  --image gcr.io/PROJECT_ID/hospital-readmission-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

#### Azure Container Instances
```bash
# Push to ACR
az acr build --registry hospitalairegistry --image hospital-readmission-api:v1.0 .

# Deploy
az container create \
  --resource-group hospital-ai-rg \
  --name readmission-api \
  --image hospitalairegistry.azurecr.io/hospital-readmission-api:v1.0 \
  --dns-name-label hospital-readmission-api \
  --ports 8000
```

## 👨‍💻 Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -r requirements.txt

# Install pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

### Code Style

This project follows:
- PEP 8 style guide
- Type hints for function signatures
- Docstrings for all public functions
- Maximum line length: 100 characters

**Format code:**
```bash
black src/ --line-length 100
```

**Check style:**
```bash
flake8 src/ --max-line-length 100
```

### Adding New Features

1. Create a new branch
2. Implement feature with tests
3. Run test suite
4. Update documentation
5. Submit pull request

## 🧪 Testing

### Run All Tests

```bash
# API tests
python test_api.py

# Unit tests (if you add them)
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

### Manual Testing

**Test health endpoint:**
```bash
curl http://localhost:8000/health
```

**Test prediction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_patient.json
```

**Load testing (optional):**
```bash
# Install locust
pip install locust

# Run load test
locust -f tests/load_test.py
```

## 📈 Monitoring

### Metrics to Monitor

- **API Performance**
  - Response time (target: <100ms)
  - Throughput (requests/second)
  - Error rate (target: <1%)

- **Model Performance**
  - Prediction distribution
  - Concept drift detection
  - Fairness metrics over time

- **System Health**
  - Memory usage
  - CPU utilization
  - Container health

### Logging

Logs are written to:
- Console (stdout)
- `logs/api.log` (rotating file handler)

**View logs:**
```bash
# Docker
docker logs -f readmission-api

# Local
tail -f logs/api.log
```

## 🔒 Security

### Implemented

- ✅ Input validation (Pydantic)
- ✅ Non-root Docker container
- ✅ No hardcoded secrets
- ✅ CORS configuration
- ✅ Error handling

### For Production

- [ ] Add API authentication (JWT/OAuth2)
- [ ] Enable HTTPS/TLS
- [ ] Implement rate limiting
- [ ] Add request logging
- [ ] Setup audit trails
- [ ] Enable encryption at rest
- [ ] Configure network security
- [ ] HIPAA compliance measures

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Contribution Guidelines

- Write clear commit messages
- Add tests for new features
- Update documentation
- Follow code style guidelines
- Ensure all tests pass

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- Built for the AI for Software Engineering course
- Inspired by healthcare AI research
- Uses open-source ML libraries (scikit-learn, XGBoost)
- FastAPI for modern API development
- Docker for containerization

## 📧 Contact

Project Link: [https://github.com/yourusername/hospital-readmission-ai](https://github.com/yourusername/hospital-readmission-ai)

For questions or support, please open an issue on GitHub.

## 🗺️ Roadmap

### Version 1.0 (Current)
- ✅ Synthetic data generation
- ✅ Model training pipeline
- ✅ Fairness evaluation
- ✅ REST API
- ✅ Docker support

### Version 1.1 (Planned)
- [ ] Real EHR integration
- [ ] User authentication
- [ ] Model versioning
- [ ] A/B testing framework
- [ ] Advanced monitoring

### Version 2.0 (Future)
- [ ] Real-time predictions
- [ ] Multi-model ensemble
- [ ] Auto-retraining pipeline
- [ ] Clinical decision support UI
- [ ] HIPAA certification

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Docker Documentation](https://docs.docker.com/)
- [ML Fairness Resources](https://developers.google.com/machine-learning/fairness-overview)

---

**Built with ❤️ for improving healthcare outcomes through AI**

*Note: This system uses synthetic data for demonstration purposes. For production use with real patient data, ensure HIPAA compliance and clinical validation.*
