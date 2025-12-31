import numpy as np
import pandas as pd
import pickle

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from src.iqr_capper import IQRCapper


# load Data
df = pd.read_csv("data/clean_data.csv")
target = "price"
x = df.drop(columns=[target])
y = df[target]


# column selection
num_cols = x.select_dtypes(include=["int64","float64"]).columns
cat_cols = x.select_dtypes(include=["object"]).columns



# Numeric pipeline
num_pipeline = Pipeline(steps=[
    ('iqr', IQRCapper()),
    ('Scaler', StandardScaler())
])

# Categorical Pipeline
cat_pipeline = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine Everything
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ]
)

# Final Model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

#Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

#Train Model
model.fit(X_train, y_train)
print("feature used by model:")
print(model.feature_names_in_)

#Evalute
y_pred = model.predict(X_test)
print ("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

#Save Model (FOR FASTAPI)
with open ("model.pkl", "wb") as f:
    pickle.dump(model, f)


     
            
            


    

