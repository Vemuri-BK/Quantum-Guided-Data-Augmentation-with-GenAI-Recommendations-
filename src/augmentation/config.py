"""
Medical constraints and configuration for healthcare data augmentation.
Based on EDA analysis of diabetes dataset.
"""

# Medical validity ranges from EDA analysis
MEDICAL_CONSTRAINTS = {
    'glucose': (44, 199),
    'blood_pressure': (24, 122),
    'bmi': (18.2, 67.1),
    'insulin': (14, 846),
    'pregnancies': (0, 17),
    'skin_thickness': (7, 99),
    'age': (21, 81)
}

# Augmentation noise coefficients
NOISE_COEFFICIENTS = {
    'glucose': 0.10,      # 10% of standard deviation
    'bmi': 0.12,          # 12% of standard deviation
    'blood_pressure': 0.08, # 8% of standard deviation
    'age': 0.05           # 5% of standard deviation
}
