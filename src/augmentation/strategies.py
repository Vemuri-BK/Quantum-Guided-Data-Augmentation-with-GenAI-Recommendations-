"""
Augmentation strategies for quantum-guided data generation.
Healthcare-aware implementations with medical constraint validation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from abc import ABC, abstractmethod

from .config import MEDICAL_CONSTRAINTS, NOISE_COEFFICIENTS


class BaseStrategy(ABC):
    """Abstract base class for augmentation strategies."""
    
    @abstractmethod
    def augment(self, df: pd.DataFrame, 
                augmentation_ratio: float = 0.5) -> pd.DataFrame:
        """Generate augmented data maintaining medical constraints."""
        pass


class GaussianNoise(BaseStrategy):
    """
    Healthcare-aware Gaussian noise augmentation strategy.
    Applies controlled noise within medical validity ranges.
    """
    
    def __init__(self, medical_constraints: Dict = None):
        self.constraints = medical_constraints or MEDICAL_CONSTRAINTS
        self.noise_coefficients = NOISE_COEFFICIENTS
    
    def augment(self, df: pd.DataFrame, 
                augmentation_ratio: float = 0.5) -> pd.DataFrame:
        """
        Apply Gaussian noise to numerical features within medical bounds.
        
        Args:
            df: Original healthcare dataset
            augmentation_ratio: Ratio of synthetic to original data
            
        Returns:
            Augmented dataset with medical constraint compliance
        """
        n_synthetic = int(len(df) * augmentation_ratio)
        
        # Select random rows for augmentation
        selected_indices = np.random.choice(len(df), n_synthetic, replace=True)
        synthetic_data = df.iloc[selected_indices].copy()
        
        # Apply noise to each numerical feature
        for column in df.select_dtypes(include=[np.number]).columns:
            if column in self.noise_coefficients:
                # Calculate noise intensity
                std_dev = df[column].std()
                noise_intensity = std_dev * self.noise_coefficients[column]
                
                # Generate Gaussian noise
                noise = np.random.normal(0, noise_intensity, n_synthetic)
                
                # Apply noise while maintaining medical constraints
                synthetic_data[column] = self._apply_constrained_noise(
                    synthetic_data[column], noise, column
                )
        
        return pd.concat([df, synthetic_data], ignore_index=True)
    
    def _apply_constrained_noise(self, values: pd.Series, 
                               noise: np.ndarray, 
                               column: str) -> pd.Series:
        """Apply noise while ensuring medical constraint compliance."""
        noisy_values = values + noise
        
        if column in self.constraints:
            min_val, max_val = self.constraints[column]
            noisy_values = np.clip(noisy_values, min_val, max_val)
        
        return noisy_values
