🏠 House Price Prediction (ML + FastAPI + Docker)

End-to-end Machine Learning project covering EDA, feature engineering, model training, API deployment, and Dockerization.

📊 Exploratory Data Analysis (EDA)

EDA was performed to:

Understand feature distributions

Detect missing values and skewness

Identify heavy outliers in numerical features

Analyze relationship between features and target (price)

Key Insight:
Outliers represent valid high-value houses, so instead of removing rows, IQR-based capping was applied.

⚙️ Feature Engineering & Model

Custom IQR Outlier Capper

StandardScaler for numerical features

OneHotEncoder for categorical features

Linear Regression model

All preprocessing implemented using a single sklearn Pipeline

🚀 Run Locally
python -m train
uvicorn app:app --reload


Swagger UI:

http://127.0.0.1:8000/docs

🐳 Run with Docker
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api


Swagger UI:

http://localhost:8000/docs

📁 Project Structure
project/
|__ data/
|     |__ clean_data.csv
|   
|
|__notebooks/
|     |__ eda.ipynb
|
├── src/
│   ├── iqr_capper.py
|   
│__ train.py
├── app.py
├── model.pkl
├── requirements.txt
├── Dockerfile
└── README.md



✨ Author

Ajit Rout

