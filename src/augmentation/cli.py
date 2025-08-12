import argparse
import pandas as pd
from pathlib import Path
import os

from .strategies import GaussianNoise
from .validators import MedicalValidator

def main():
    parser = argparse.ArgumentParser(
        description="Healthcare Data Augmentation CLI"
    )
    parser.add_argument("--input", "-i", required=True, help="Input CSV file path")
    parser.add_argument("--output", "-o", required=True, help="Output augmented CSV file path")
    parser.add_argument("--ratio", "-r", type=float, default=0.2, help="Augmentation ratio (default: 0.2)")
    parser.add_argument("--validate", "-v", action="store_true", help="Generate medical validation report")
    
    args = parser.parse_args()
    
    try:
        # Ensure output directory exists - PROFESSIONAL ENHANCEMENT
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load dataset
        print(f"Loading dataset: {args.input}")
        df = pd.read_csv(args.input)
        print(f"Original dataset: {df.shape}")
        
        # Apply augmentation
        strategy = GaussianNoise()
        augmented_df = strategy.augment(df, args.ratio)
        print(f"Augmented dataset: {augmented_df.shape}")
        
        # Medical validation
        if args.validate:
            validator = MedicalValidator()
            report = validator.generate_validation_report(augmented_df)
            print("\n" + report)
        
        # Save augmented data - NOW WITH DIRECTORY CREATION
        augmented_df.to_csv(args.output, index=False)
        print(f"✅ Augmented data saved: {args.output}")
        print(f"✅ CLI execution completed successfully")
        
    except FileNotFoundError as e:
        print(f"❌ File error: {e}")
        print("   Please check input file path exists")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
