import pandas as pd
from src.augmentation.strategies import GaussianNoise
from src.augmentation.validators import MedicalValidator

def main():
    print("VALIDATION TEST - Quantum-Guided Data Augmentation")
    print("=" * 50)
    
    try:
        # Load dataset
        df = pd.read_csv('data/processed/clean.csv')
        print(f'✅ Original dataset loaded: {df.shape}')
        
        # Apply augmentation
        strategy = GaussianNoise()
        augmented_df = strategy.augment(df, 0.2)
        print(f'✅ Augmented dataset created: {augmented_df.shape}')
        
        # Validate medical constraints
        validator = MedicalValidator()
        results = validator.validate_feature_ranges(augmented_df)
        
        print('\n📊 VALIDATION RESULTS:')
        print('-' * 30)
        
        # Debug: Check if results exist
        if not results:
            print("❌ No validation results - checking validator...")
            print(f"Available constraints: {list(validator.constraints.keys())}")
            print(f"Dataset columns: {list(augmented_df.columns)}")
            return
        
        # Display individual results
        for feature, is_valid in results.items():
            status = "✅ VALID" if is_valid else "❌ INVALID"
            print(f'{feature.upper():15} : {status}')
        
        # Generate detailed report
        print('\n📋 DETAILED MEDICAL VALIDATION:')
        report = validator.generate_validation_report(augmented_df)
        print(report)
        
        # Final assessment
        all_valid = all(results.values())
        if all_valid:
            print('🎉 ALL MEDICAL CONSTRAINTS PRESERVED')
            print('✅ INTEGRATION TEST PASSED - READY FOR QUANTUM PHASE')
        else:
            failed_features = [f for f, v in results.items() if not v]
            print(f'⚠️  Failed features: {failed_features}')
            
    except Exception as e:
        print(f"❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
