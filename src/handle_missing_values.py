import os
from abc import ABC, abstractmethod
import pandas as pd

class MissingValueHandlingStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        pass

class MeanImputer(MissingValueHandlingStrategy):
    def handle(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df[col] = df[col].fillna(df[col].mean())
        return df