import pandas as pd
from abc import ABC, abstractmethod

class FeatureEncoder(ABC):
    @abstractmethod
    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        pass

class OrdinalEncoder(FeatureEncoder):
    def __init__(self, config: dict):
        self.column_name = config["column_name"]
        mapping_key = next(k for k in config.keys() if k.endswith("_mapping"))
        self.mapping = config[mapping_key]

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        df[self.column_name] = df[self.column_name].map(self.mapping)
        return df

class NominalEncoder(FeatureEncoder):
    def __init__(self, columns: list):
        self.columns = columns

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        df = pd.get_dummies(df, columns=self.columns, drop_first=True)
        return df
