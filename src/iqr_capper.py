import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, x, y=None):
        x = pd.DataFrame(x)
        self.bounds_ = {}

        for col in x.columns:
            Q1 = x[col].quantile(0.25)
            Q3 = x[col].quantile(0.75)
            IQR = Q3 - Q1

            self.bounds_[col] = (
                Q1 - self.factor * IQR,
                Q3 + self.factor * IQR
            )
            
        return self
    
    def transform(self, x):
        x = pd.DataFrame(x).copy()
        for col, (low, high) in self.bounds_.items():
            x[col] = x[col].clip(low, high)

        return x.values    