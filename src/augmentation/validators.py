"""
Enhanced medical constraint validation for healthcare data augmentation.
Ensures all synthetic data maintains clinical validity with robust error handling.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path
import warnings

from .config import MEDICAL_CONSTRAINTS, NOISE_COEFFICIENTS


class MedicalValidator:
    """
    Enhanced validator for augmented healthcare data with clinical constraints.
    Provides comprehensive validation, reporting, and error handling.
    """
    
    def __init__(self, constraints: Dict = None, strict_mode: bool = True):
        """
        Initialize medical validator with enhanced capabilities.
        
        Args:
            constraints: Medical constraint ranges for validation
            strict_mode: If True, raises exceptions for validation failures
        """
        self.constraints = constraints or MEDICAL_CONSTRAINTS
        self.strict_mode = strict_mode
        self.column_mapping = {}
        self.validation_history = []
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def create_column_mapping(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Create robust column mapping between constraints and dataset columns.
        Handles case sensitivity and naming variations.
        
        Args:
            df: Dataset to analyze for column mapping
            
        Returns:
            Dictionary mapping constraint keys to actual column names
        """
        column_mapping = {}
        unmapped_constraints = []
        
        for constraint_col in self.constraints.keys():
            mapped = False
            
            # Direct match (case-sensitive)
            if constraint_col in df.columns:
                column_mapping[constraint_col] = constraint_col
                mapped = True
            else:
                # Case-insensitive matching
                for df_col in df.columns:
                    if constraint_col.lower() == df_col.lower():
                        column_mapping[constraint_col] = df_col
                        mapped = True
                        break
                
                # Alternative naming patterns
                if not mapped:
                    alternative_names = self._get_alternative_names(constraint_col)
                    for alt_name in alternative_names:
                        if alt_name in df.columns:
                            column_mapping[constraint_col] = alt_name
                            mapped = True
                            break
            
            if not mapped:
                unmapped_constraints.append(constraint_col)
        
        # Log mapping results
        if column_mapping:
            self.logger.info(f"Successfully mapped {len(column_mapping)} constraints to dataset columns")
        
        if unmapped_constraints:
            warning_msg = f"Could not map constraints: {unmapped_constraints}"
            self.logger.warning(warning_msg)
            if self.strict_mode:
                warnings.warn(warning_msg)
        
        self.column_mapping = column_mapping
        return column_mapping
    
    def _get_alternative_names(self, column_name: str) -> List[str]:
        """
        Generate alternative column name patterns for robust matching.
        
        Args:
            column_name: Original constraint column name
            
        Returns:
            List of alternative naming patterns
        """
        alternatives = []
        
        # Common healthcare naming patterns
        name_mappings = {
            'glucose': ['Glucose', 'blood_glucose', 'BloodGlucose'],
            'blood_pressure': ['BloodPressure', 'BP', 'blood_pressure'],
            'bmi': ['BMI', 'body_mass_index', 'BodyMassIndex'],
            'insulin': ['Insulin', 'insulin_level'],
            'pregnancies': ['Pregnancies', 'pregnancy_count', 'num_pregnancies'],
            'skin_thickness': ['SkinThickness', 'skin_fold', 'triceps'],
            'age': ['Age', 'patient_age', 'years']
        }
        
        if column_name.lower() in name_mappings:
            alternatives = name_mappings[column_name.lower()]
        
        return alternatives
    
    def validate_feature_ranges(self, df: pd.DataFrame, 
                              create_mapping: bool = True) -> Dict[str, bool]:
        """
        Enhanced validation of all features within medical bounds.
        
        Args:
            df: Dataset to validate
            create_mapping: Whether to create column mapping automatically
            
        Returns:
            Dictionary with validation results for each feature
        """
        if create_mapping or not self.column_mapping:
            self.create_column_mapping(df)
        
        validation_results = {}
        validation_details = {}
        
        for constraint_col, df_col in self.column_mapping.items():
            if df_col not in df.columns:
                self.logger.error(f"Column {df_col} not found in dataset")
                validation_results[constraint_col] = False
                continue
            
            min_val, max_val = self.constraints[constraint_col]
            feature_data = df[df_col]
            
            # Check for missing values
            if feature_data.isnull().any():
                null_count = feature_data.isnull().sum()
                self.logger.warning(f"Found {null_count} null values in {df_col}")
                if self.strict_mode:
                    validation_results[constraint_col] = False
                    continue
            
            # Validate ranges
            within_bounds = feature_data.between(min_val, max_val, inclusive='both').all()
            validation_results[constraint_col] = within_bounds
            
            # Store detailed validation information
            validation_details[constraint_col] = {
                'column_name': df_col,
                'constraint_range': (min_val, max_val),
                'actual_range': (feature_data.min(), feature_data.max()),
                'valid': within_bounds,
                'violations': len(feature_data[(feature_data < min_val) | (feature_data > max_val)]),
                'null_values': feature_data.isnull().sum()
            }
        
        # Store validation history
        self.validation_history.append({
            'timestamp': pd.Timestamp.now(),
            'dataset_shape': df.shape,
            'results': validation_results,
            'details': validation_details
        })
        
        return validation_results
    
    def generate_validation_report(self, df: pd.DataFrame, 
                                 include_statistics: bool = True,
                                 include_recommendations: bool = True) -> str:
        """
        Generate comprehensive medical validation report with enhanced details.
        
        Args:
            df: Dataset to analyze
            include_statistics: Include statistical analysis in report
            include_recommendations: Include improvement recommendations
            
        Returns:
            Formatted validation report string
        """
        if not self.column_mapping:
            self.create_column_mapping(df)
        
        results = self.validate_feature_ranges(df, create_mapping=False)
        
        report = "ENHANCED MEDICAL CONSTRAINT VALIDATION REPORT\n"
        report += "=" * 60 + "\n"
        report += f"Dataset Shape: {df.shape}\n"
        report += f"Validation Timestamp: {pd.Timestamp.now()}\n"
        report += f"Mapped Features: {len(self.column_mapping)}/{len(self.constraints)}\n\n"
        
        # Feature-by-feature validation
        report += "FEATURE VALIDATION RESULTS:\n"
        report += "-" * 40 + "\n"
        
        total_violations = 0
        
        for constraint_col, df_col in self.column_mapping.items():
            if df_col not in df.columns:
                continue
                
            min_val, max_val = self.constraints[constraint_col]
            feature_data = df[df_col]
            actual_min, actual_max = feature_data.min(), feature_data.max()
            
            # Validation status
            is_valid = results.get(constraint_col, False)
            status = "✅ VALID" if is_valid else "❌ INVALID"
            
            report += f"{constraint_col.upper()}: {status}\n"
            report += f"  Dataset Column: {df_col}\n"
            report += f"  Expected Range: [{min_val}, {max_val}]\n"
            report += f"  Actual Range: [{actual_min:.2f}, {actual_max:.2f}]\n"
            
            # Violation analysis
            if not is_valid:
                violations = feature_data[(feature_data < min_val) | (feature_data > max_val)]
                violation_count = len(violations)
                total_violations += violation_count
                
                report += f"  ⚠️  Violations: {violation_count} ({violation_count/len(df)*100:.1f}%)\n"
                report += f"  Out-of-bounds values: {violations.min():.2f} to {violations.max():.2f}\n"
            
            # Statistical analysis
            if include_statistics:
                report += f"  Mean: {feature_data.mean():.2f}\n"
                report += f"  Std Dev: {feature_data.std():.2f}\n"
                report += f"  Null Values: {feature_data.isnull().sum()}\n"
            
            report += "\n"
        
        # Summary statistics
        valid_features = sum(1 for v in results.values() if v)
        total_features = len(results)
        
        report += "VALIDATION SUMMARY:\n"
        report += "-" * 20 + "\n"
        report += f"Valid Features: {valid_features}/{total_features}\n"
        report += f"Success Rate: {valid_features/total_features*100:.1f}%\n"
        report += f"Total Violations: {total_violations}\n"
        
        # Recommendations
        if include_recommendations and total_violations > 0:
            report += "\nRECOMMENDATIONS:\n"
            report += "-" * 15 + "\n"
            
            for constraint_col, is_valid in results.items():
                if not is_valid:
                    report += f"• {constraint_col}: Apply stricter noise constraints during augmentation\n"
            
            report += "• Consider reducing augmentation noise coefficients\n"
            report += "• Review medical constraint ranges for accuracy\n"
            report += "• Implement post-augmentation clipping for critical features\n"
        
        # Unmapped constraints warning
        unmapped = set(self.constraints.keys()) - set(self.column_mapping.keys())
        if unmapped:
            report += f"\n⚠️  UNMAPPED CONSTRAINTS: {list(unmapped)}\n"
            report += "Consider updating constraint keys to match dataset columns.\n"
        
        return report
    
    def validate_augmentation_quality(self, original_df: pd.DataFrame, 
                                   augmented_df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate augmentation quality by comparing original and augmented datasets.
        
        Args:
            original_df: Original dataset before augmentation
            augmented_df: Dataset after augmentation
            
        Returns:
            Quality assessment metrics
        """
        if not self.column_mapping:
            self.create_column_mapping(augmented_df)
        
        quality_metrics = {
            'size_increase': len(augmented_df) - len(original_df),
            'augmentation_ratio': (len(augmented_df) - len(original_df)) / len(original_df),
            'feature_count': len(augmented_df.columns),
            'medical_compliance': {},
            'statistical_preservation': {}
        }
        
        # Medical constraint compliance
        validation_results = self.validate_feature_ranges(augmented_df)
        quality_metrics['medical_compliance'] = {
            'all_features_valid': all(validation_results.values()),
            'valid_feature_count': sum(1 for v in validation_results.values() if v),
            'total_feature_count': len(validation_results),
            'compliance_rate': sum(1 for v in validation_results.values() if v) / len(validation_results)
        }
        
        # Statistical preservation analysis
        for constraint_col, df_col in self.column_mapping.items():
            if df_col in original_df.columns and df_col in augmented_df.columns:
                orig_mean = original_df[df_col].mean()
                aug_mean = augmented_df[df_col].mean()
                orig_std = original_df[df_col].std()
                aug_std = augmented_df[df_col].std()
                
                quality_metrics['statistical_preservation'][constraint_col] = {
                    'mean_preservation': abs(orig_mean - aug_mean) / orig_mean,
                    'std_preservation': abs(orig_std - aug_std) / orig_std,
                    'mean_change': aug_mean - orig_mean,
                    'std_change': aug_std - orig_std
                }
        
        return quality_metrics
    
    def export_validation_history(self, filepath: Union[str, Path]) -> None:
        """
        Export validation history to file for analysis.
        
        Args:
            filepath: Path to export validation history
        """
        if not self.validation_history:
            self.logger.warning("No validation history to export")
            return
        
        history_df = pd.DataFrame([
            {
                'timestamp': entry['timestamp'],
                'dataset_rows': entry['dataset_shape'][0],
                'dataset_cols': entry['dataset_shape'][1],
                'valid_features': sum(1 for v in entry['results'].values() if v),
                'total_features': len(entry['results']),
                'compliance_rate': sum(1 for v in entry['results'].values() if v) / len(entry['results'])
            }
            for entry in self.validation_history
        ])
        
        history_df.to_csv(filepath, index=False)
        self.logger.info(f"Validation history exported to {filepath}")
