# ============================================================
# TASK 2: Model Training and Evaluation
# Dating App Match Prediction
# ============================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
import pickle
import os

os.makedirs('models', exist_ok=True)

# ── STEP 1: Load Processed Data ─────────────────────────────
df = pd.read_csv('data/processed_data.csv')

X = df.drop(columns=['match_outcome_encoded'])
y = df['match_outcome_encoded']

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# WHY: Separate features (X) from target (y) before training.

# ── STEP 2: Train/Test Split ────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {X_train.shape[0]}")
print(f"Test size:  {X_test.shape[0]}")

# WHY: 80% train, 20% test is standard split.
# stratify=y ensures each class has equal representation in both splits.
# random_state=42 makes results reproducible every run.

# ── STEP 3: Train Random Forest ─────────────────────────────
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,    # 100 decision trees in the forest
    max_depth=15,        # limit tree depth to avoid overfitting
    random_state=42,     # reproducibility
    n_jobs=-1,           # use all CPU cores for speed
    class_weight='balanced'  # handles any slight class imbalance
)

model.fit(X_train, y_train)
print("Training complete!")

# WHY Random Forest:
# - Handles mixed numeric + categorical features well
# - Gives feature importance scores (explainability)
# - Robust to outliers
# - Better than Logistic Regression for 10-class problem
# - Easier to interpret than Neural Networks

# ── STEP 4: Evaluate Model ──────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')

print(f"\n{'='*40}")
print(f"  Accuracy:       {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Macro F1 Score: {f1:.4f}")
print(f"{'='*40}")

# WHY these metrics:
# Accuracy = % of predictions correct overall
# Macro F1 = average F1 across all 10 classes equally weighted
# Good for balanced dataset like ours (~5000 per class)

# ── STEP 5: Detailed Classification Report ──────────────────
# Load label encoder to show class names
with open('models/label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# WHY: Shows precision/recall/f1 per class.
# Tells us which match outcomes are hardest to predict.

# ── STEP 6: Feature Importance ──────────────────────────────
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))

# WHY: Feature importance tells us WHAT drives match outcomes.
# Useful insight for the dating app product team.

# ── STEP 7: Save Model ──────────────────────────────────────
with open('models/model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save feature columns list — needed in app to align input correctly
feature_cols = X.columns.tolist()
with open('models/feature_cols.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

print("\n✅ Saved: models/model.pkl")
print("✅ Saved: models/feature_cols.pkl")