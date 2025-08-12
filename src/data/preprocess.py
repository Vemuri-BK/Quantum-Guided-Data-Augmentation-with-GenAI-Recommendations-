from typing import List, Optional
import numpy as np
import pandas as pd

# These columns often have 0 meaning "missing" in healthcare data
HEALTHCARE_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def replace_zeros_with_missing(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Replace 0 values with NaN in specified columns"""
    df_clean = df.copy()
    
    # Use default healthcare columns if none specified
    cols_to_clean = columns or [col for col in HEALTHCARE_ZERO_COLUMNS if col in df.columns]
    
    for column in cols_to_clean:
        if column in df_clean.columns:
            zeros_count = (df_clean[column] == 0).sum()
            df_clean[column] = df_clean[column].replace(0, np.nan)
            print(f"📊 {column}: Replaced {zeros_count} zeros with NaN")
    
    return df_clean

def fill_missing_with_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with column means for numeric data"""
    df_filled = df.copy()
    
    numeric_columns = df_filled.select_dtypes(include=[np.number]).columns
    
    for column in numeric_columns:
        missing_count = df_filled[column].isnull().sum()
        if missing_count > 0:
            mean_value = df_filled[column].mean()
            df_filled[column] = df_filled[column].fillna(mean_value)
            print(f"🔧 {column}: Filled {missing_count} missing values with mean ({mean_value:.2f})")
    
    return df_filled

def clean_dataset(df: pd.DataFrame, zero_as_missing_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Complete data cleaning pipeline"""
    print("🧹 Starting data cleaning...")
    
    # Step 1: Replace zeros with NaN
    df_clean = replace_zeros_with_missing(df, zero_as_missing_columns)
    
    # Step 2: Fill missing values with means
    df_clean = fill_missing_with_mean(df_clean)
    
    print("✅ Data cleaning completed!")
    return df_clean

if __name__ == "__main__":
    # Test the functions
    print("Data preprocessing module ready!")
