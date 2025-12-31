from fastapi import FastAPI
from pydantic import BaseModel
from src.iqr_capper import IQRCapper
import pandas as pd
import numpy as np
import pickle

#Load trained pipeline
with open ("model.pkl","rb") as f:
    model = pickle.load(f)
    print("Model expects these features")
    print(model.feature_names_in_)

    app = FastAPI(title="House price Prediction API")

#INPUT Schema 
class HouseInput(BaseModel):
    bedrooms: int
    bathrooms: float
    sqft_living: int
    sqft_lot: int
    floors: float
    waterfront: int
    view: int
    condition: int
    grade: int
    sqft_above: int
    sqft_basement: int
    yr_built: int
    yr_renovated: int
    zipcode: int
    lat: float
    long: float
    sqft_living15: int
    sqft_lot15: int
    year: int
    month: int
    day: int
    dayofweek: int


# prediction Endpoint
@app.post("/predict")
def predict_price(data: HouseInput):
    
    #convert input to Dataframe
    df = pd.DataFrame([data.dict()])

    #predict model
    prediction = model.predict(df)[0]

    return {"predicted_price": float(prediction)}




        