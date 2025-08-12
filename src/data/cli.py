import argparse
import pandas as pd
from .loader import load_csv
from .preprocess import clean_dataset

def main():
    """Command line interface for data cleaning"""
    parser = argparse.ArgumentParser(description="Clean your dataset for augmentation")
    parser.add_argument("--in", dest="input_file", required=True, help="Input CSV file path")
    parser.add_argument("--out", dest="output_file", required=True, help="Output cleaned CSV file path")
    parser.add_argument("--zero-as-missing", nargs="*", default=None,
                        help="Columns where 0 should be treated as missing")
    
    args = parser.parse_args()
    
    try:
        # Load the dataset
        print(f"📁 Loading dataset from: {args.input_file}")
        df = load_csv(args.input_file)
        
        # Clean the dataset
        df_clean = clean_dataset(df, args.zero_as_missing)
        
        # Save cleaned dataset
        df_clean.to_csv(args.output_file, index=False)
        print(f"💾 Saved cleaned dataset to: {args.output_file}")
        
        # Show summary
        print("\n📈 Summary:")
        print(f"Original shape: {df.shape}")
        print(f"Final shape: {df_clean.shape}")
        print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
