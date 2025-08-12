from pathlib import Path
import pandas as pd

def load_csv(path: str) -> pd.DataFrame:
    """Load CSV file and return DataFrame"""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    print(f"✅ Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

if __name__ == "__main__":
    # Test the function
    print("Data loader module ready!")
