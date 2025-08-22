import os
import pandas as pd
from abc import ABC, abstractmethod

class FeatureBinner (ABC):
    @abstractmethod
    def bin(self, df: pd.DataFrame) -> pd.DataFrame:
        pass

class TenureBinner(FeatureBinner):
    def __init__(self, config: dict):
        self.column_name = config["column_name"]
        self.bins = config["tenure_bins"]

    def bin(self, df: pd.DataFrame) -> pd.DataFrame:
        # Convert column to numeric
        df[self.column_name] = pd.to_numeric(df[self.column_name], errors='coerce')
        
        # Convert bin edges to floats
        bin_edges = [float(v[0]) for v in self.bins.values()] + [float(list(self.bins.values())[-1][1])]
        
        # Create binned column
        df["TenureBins"] = pd.cut(
            df[self.column_name],
            bins=bin_edges,
            labels=list(self.bins.keys()),
            right=False
        )

        df.drop(columns=[self.column_name], inplace=True)
        
        return df

    
class PaymentReliabilityBinner(FeatureBinner):
    def __init__(self, config: dict):
        self.column_name = config["column_name"]
        self.bins = config["payment_reliability_bins"]

    def bin(self, df: pd.DataFrame) -> pd.DataFrame:
        def map_category(x):
            for label, values in self.bins.items():
                if x in values:
                    return label
            return "Other"
        df['PaymentReliabilityIndicator'] = df[self.column_name].apply(map_category)
        df.drop(columns=[self.column_name], inplace=True)
        return df