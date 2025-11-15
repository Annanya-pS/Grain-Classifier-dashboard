import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("="*60)
print("GRAIN CLASSIFIER MODEL TRAINING")
print("="*60)

# --- 1. Load and Prepare Data ---
try:
    df = pd.read_csv('grain_data.csv')
    print(f"\n✓ Successfully loaded data: {len(df)} samples")
except FileNotFoundError:
    print("\n✗ Error: 'grain_data.csv' not found.")
    print("Please run 'generate_sample_data.py' first to create the dataset.")
    exit()

# Display class distribution
print("\nOriginal class distribution:")
print(df['material_type'].value_counts())

# Separate features and target
X = df.drop('material_type', axis=1)
y = df['material_type']

print(f"\nFeatures: {list(X.columns)}")
print(f"Number of features: {X.shape[1]}")

# --- 2. Encode Target Variable ---
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"\nTarget classes: {list(le.classes_)}")

# --- 3. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")

# --- 4. Handle Imbalanced Data (Apply SMOTE) ---
print("\n" + "="*60)
print("APPLYING SMOTE TO BALANCE TRAINING DATA")
print("="*60)

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("\nClass distribution BEFORE SMOTE:")
unique, counts = np.unique(y_train, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  {le.classes_[cls]}: {count} samples")

print("\nClass distribution AFTER SMOTE:")
unique, counts = np.unique(y_train_resampled, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  {le.classes_[cls]}: {count} samples")

# --- 5. Train Model ---
print("\n" + "="*60)
print("TRAINING RANDOM FOREST CLASSIFIER")
print("="*60)

model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    n_jobs=-1,
    max_depth=10,
    min_samples_split=5
)

model.fit(X_train_resampled, y_train_resampled)
print("\n✓ Model training complete!")

# --- 6. Evaluate Model ---
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

predictions = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=le.classes_))

# Feature importance
print("\nTop 5 Most Important Features:")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for idx, row in feature_importance.head(5).iterrows():
    print(f"  {row['feature']}: {row['importance']:.4f}")

# --- 7. Export Artifacts ---
print("\n" + "="*60)
print("EXPORTING MODEL ARTIFACTS")
print("="*60)

joblib.dump(model, 'grain_model.pkl')
joblib.dump(le, 'label_encoder.pkl')

print("\n✓ 'grain_model.pkl' exported successfully")
print("✓ 'label_encoder.pkl' exported successfully")

# Save feature importance for reference
feature_importance.to_csv('feature_importance.csv', index=False)
print("✓ 'feature_importance.csv' exported successfully")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print("\nNext step: Run 'streamlit run app.py' to launch the dashboard")

# Import numpy for the script
import numpy as np