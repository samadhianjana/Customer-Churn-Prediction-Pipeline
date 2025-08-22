import os
import sys
import pandas as pd
from typing import Dict
import numpy as np
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_ingestion import DataIngestorCSV
from data_cleaning import DataCleaningStringtoFloat, DropColumns
from handle_missing_values import MeanImputer
from outlier_detection import OutlierDetector, IQROutlierDetection
from feature_engineering import ServiceAdoptionScore, AvgChargePerService
from feature_binning import TenureBinner, PaymentReliabilityBinner
from feature_encoding import OrdinalEncoder, NominalEncoder
from feature_scaling import StandardScalingStrategy
from data_splitter import SimpleTrainTestSplitStrategy

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))
from config import get_data_paths, get_columns, get_data_cleaning_config, get_missing_values_config, get_outlier_config, get_binning_config, get_feature_engineering_config, get_encoding_config, get_scaling_config, get_splitting_config

def data_pipeline(
    data_path: str= 'data/raw/dataset.csv',
    target_column: str = 'Churn',
    test_size: float = 0.2,
    force_rebuild: bool = False
) -> Dict[str, np.ndarray]:
    
    pd.set_option('display.max_columns', None)

    data_paths = get_data_paths()
    columns = get_columns()
    data_cleaning_config = get_data_cleaning_config()
    missing_values_config = get_missing_values_config()
    outlier_config = get_outlier_config()
    binning_config = get_binning_config()
    feature_engineering_config = get_feature_engineering_config()
    encoding_config = get_encoding_config()
    scaling_config = get_scaling_config()
    splitting_config = get_splitting_config()

    # --------------- Step 1: Ingest the Data -----------------------------

    print('Step 1: Data Ingestion')
    artifacts_dir = os.path.join(os.path.dirname(__file__), '..', data_paths['data_artifacts_dir'])
    X_train_path = os.path.join(artifacts_dir, 'X_train.csv')
    y_train_path = os.path.join(artifacts_dir, 'y_train.csv')
    X_test_path = os.path.join(artifacts_dir, 'X_test.csv')
    y_test_path = os.path.join(artifacts_dir, 'y_test.csv')

    ingestor = DataIngestorCSV()
    df = ingestor.ingest(data_path)
    print(f'Data ingested from {data_path} with shape {df.shape}')
    print(f'Dataframe \n{df.head()} ')

    # ------------------- Step 2: Clean the Data --------------------------------

    print('Step 2: Data Cleaning')
    data_cleaner = DataCleaningStringtoFloat()
    drop_columns = DropColumns()
    df = data_cleaner.clean(df.copy(), data_cleaning_config['totalcharge']['column_name'])
    df = drop_columns.clean(df.copy(), data_cleaning_config['drop_columns'])

    print(f'Data cleaning completed \n{df['TotalCharges'].head()}')

    # -----------------Step 3: Handle Missing Values -----------------------

    print('Step 3: Handle Missing Values')
    print(f'\nMissing values in TotalCharges column before imputing: {df[missing_values_config['totalcharge']['column_name']].isnull().sum()}')

    mean_imputer = MeanImputer()
    df = mean_imputer.handle(df.copy(), missing_values_config['totalcharge']['column_name'])

    print(f'\nMissing values in TotalCharges column after imputing: {df[missing_values_config['totalcharge']['column_name']].isnull().sum()}')

    # --------------------- Step 4: Detect Outliers ----------------------

    print('Step 4: Outlier Detection')

    outlier_detector = OutlierDetector(IQROutlierDetection())
    df = outlier_detector.handle_outliers(df.copy(), outlier_config['columns'])

    print(f'Outlier detection done')

    # ------------------ Step 5: Feature Engineering ----------------

    print('Step 5: Feature Engineering')
    print(f'Shape of the dataframe before feature engineering: {df.shape}')

    service_adoption_score = ServiceAdoptionScore()
    df = service_adoption_score.create(df.copy(), feature_engineering_config['service_adoption_score']['used_columns'])

    avg_charge_per_service = AvgChargePerService()
    df = avg_charge_per_service.create(df.copy(), feature_engineering_config['avg_charge_per_service']['used_columns'])


    print(f'Shape of the dataframe after feature engineering: {df.shape}')

    # ------------------ Step 6: Feature Binning -----------------------

    print('Step 6: Feature Binning')

    tenure_binner = TenureBinner(binning_config['tenure'])
    payment_reliability_binner = PaymentReliabilityBinner(binning_config['payment_reliability_indicator'])

    df = tenure_binner.bin(df.copy())
    df = payment_reliability_binner.bin(df.copy())

    print(f'Dataframe after feature binning: \n{df.head()}')

    # ------------------ Step 7: Feature Encoding -----------------------
    print('Step 7: Feature Encoding')

    tenure_encoder = OrdinalEncoder(encoding_config['ordinal_columns']['tenure_bins'])
    contract_encoder = OrdinalEncoder(encoding_config['ordinal_columns']['contract'])
    nominal_encoder = NominalEncoder(encoding_config['nominal_columns'])

    df = tenure_encoder.encode(df.copy())
    df = contract_encoder.encode(df.copy())
    df = nominal_encoder.encode(df.copy())

    print(f'Dataframe after feature encoding: \n{df.head()}')

    # ------------------ Step 8: Feature Scaling -----------------------
    print('Step 8: Feature Scaling')

    scaler = StandardScalingStrategy()
    df = scaler.scale(df.copy(), columns_to_scale = scaling_config['columns_to_scale'])

    print(f'Dataframe after feature scaling: \n{df.head()}')

    # ------------------ Step 9: Data Splitting -----------------------
    print('Step 9: Data Splitting')

    data_splitter = SimpleTrainTestSplitStrategy(splitting_config['test_size'])
    X_train, X_test, y_train, y_test = data_splitter.split_data(df.copy(), splitting_config['target_column'])

    X_train.to_csv(X_train_path, index=False)
    X_test.to_csv(X_test_path, index=False)
    y_train.to_csv(y_train_path, index=False)
    y_test.to_csv(y_test_path, index=False)

    print(f"X train size : {X_train.shape}")
    print(f"X test size : {X_test.shape}")
    print(f"Y train size : {y_train.shape}")
    print(f"Y test size : {y_test.shape}")



    
data_pipeline()