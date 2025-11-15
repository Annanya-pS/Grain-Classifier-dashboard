import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Define material types (classes)
material_types = ['Prime Wheat', 'Barley', 'Rye', 'Foreign Object', 'Pest Contaminant']

# Number of samples per class (intentionally imbalanced)
samples_per_class = {
    'Prime Wheat': 500,
    'Barley': 80,
    'Rye': 60,
    'Foreign Object': 40,
    'Pest Contaminant': 20
}

data = []

for material, n_samples in samples_per_class.items():
    for _ in range(n_samples):
        if material == 'Prime Wheat':
            # Prime wheat characteristics
            sample = {
                'nir_900nm': np.random.uniform(0.65, 0.85),
                'nir_1100nm': np.random.uniform(0.70, 0.90),
                'nir_1300nm': np.random.uniform(0.60, 0.80),
                'capacitance': np.random.randint(400, 600),
                'optical_red': np.random.randint(180, 220),
                'optical_green': np.random.randint(150, 190),
                'optical_blue': np.random.randint(100, 140),
                'moisture_level': np.random.uniform(0.12, 0.15),
                'weight_mg': np.random.uniform(35, 45),
                'density': np.random.uniform(1.3, 1.5),
                'material_type': material
            }
        elif material == 'Barley':
            sample = {
                'nir_900nm': np.random.uniform(0.55, 0.75),
                'nir_1100nm': np.random.uniform(0.60, 0.80),
                'nir_1300nm': np.random.uniform(0.50, 0.70),
                'capacitance': np.random.randint(350, 550),
                'optical_red': np.random.randint(160, 200),
                'optical_green': np.random.randint(140, 180),
                'optical_blue': np.random.randint(90, 130),
                'moisture_level': np.random.uniform(0.10, 0.14),
                'weight_mg': np.random.uniform(30, 40),
                'density': np.random.uniform(1.2, 1.4),
                'material_type': material
            }
        elif material == 'Rye':
            sample = {
                'nir_900nm': np.random.uniform(0.50, 0.70),
                'nir_1100nm': np.random.uniform(0.55, 0.75),
                'nir_1300nm': np.random.uniform(0.45, 0.65),
                'capacitance': np.random.randint(320, 520),
                'optical_red': np.random.randint(140, 180),
                'optical_green': np.random.randint(130, 170),
                'optical_blue': np.random.randint(80, 120),
                'moisture_level': np.random.uniform(0.11, 0.15),
                'weight_mg': np.random.uniform(25, 35),
                'density': np.random.uniform(1.1, 1.3),
                'material_type': material
            }
        elif material == 'Foreign Object':
            sample = {
                'nir_900nm': np.random.uniform(0.20, 0.50),
                'nir_1100nm': np.random.uniform(0.25, 0.55),
                'nir_1300nm': np.random.uniform(0.15, 0.45),
                'capacitance': np.random.randint(100, 800),
                'optical_red': np.random.randint(50, 255),
                'optical_green': np.random.randint(50, 255),
                'optical_blue': np.random.randint(50, 255),
                'moisture_level': np.random.uniform(0.01, 0.20),
                'weight_mg': np.random.uniform(10, 100),
                'density': np.random.uniform(0.5, 3.0),
                'material_type': material
            }
        else:  # Pest Contaminant
            sample = {
                'nir_900nm': np.random.uniform(0.30, 0.60),
                'nir_1100nm': np.random.uniform(0.35, 0.65),
                'nir_1300nm': np.random.uniform(0.25, 0.55),
                'capacitance': np.random.randint(200, 400),
                'optical_red': np.random.randint(80, 150),
                'optical_green': np.random.randint(60, 130),
                'optical_blue': np.random.randint(40, 100),
                'moisture_level': np.random.uniform(0.05, 0.12),
                'weight_mg': np.random.uniform(5, 20),
                'density': np.random.uniform(0.8, 1.2),
                'material_type': material
            }
        
        data.append(sample)

# Create DataFrame
df = pd.DataFrame(data)

# Shuffle the data
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
df.to_csv('grain_data.csv', index=False)

print(f"Generated {len(df)} samples")
print("\nClass distribution:")
print(df['material_type'].value_counts())
print("\nFirst few rows:")
print(df.head())
print("\nDataset saved as 'grain_data.csv'")