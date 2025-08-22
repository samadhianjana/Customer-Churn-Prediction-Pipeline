import os
import pandas as pd
from abc import ABC, abstractmethod

class FeatureEngineering(ABC):
    @abstractmethod
    def create (self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        pass

class ServiceAdoptionScore(FeatureEngineering):
    def create (self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        services_binary = df[columns].replace({'Yes': 1, 'No': 0, 'No internet service': 0})
        df['ServiceAdoptionScore'] = services_binary.sum(axis=1)

        return df

class AvgChargePerService(FeatureEngineering):
    def create (self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        df['AvgChargePerService'] = df[columns[1]] / (df[columns[0]]+1)

        return df