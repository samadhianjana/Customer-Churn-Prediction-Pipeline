import os
import pandas as pd
from abc import ABC, abstractmethod

class DataCleaner(ABC):
    @abstractmethod
    def clean(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        pass

class DataCleaningStringtoFloat(DataCleaner):
    def clean (self, df: pd.DataFrame, col: str) ->  pd.DataFrame:
        df[col] = pd.to_numeric(df[col], errors = 'coerce')
        return df

class DropColumns(DataCleaner):
    def clean (self, df: pd.DataFrame, cols: list) -> pd.DataFrame:
        df = df.drop(columns=cols)
        return df