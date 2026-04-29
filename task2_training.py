# ============================================================
# TASK 2: Model Training and Evaluation
# Dating App Match Prediction
# ============================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pickle
import os

os.makedirs('models', exist_ok=True)

# ── STEP 1: Load Raw Data (not processed) ───────────────────
# We reload raw data and redo preprocessing with 3-class target
df = pd.read_csv('data/dating_dataset.csv')

# ── STEP 2: Group match_outcome into 3 classes ──────────────
# 10 classes was too granular — dataset has no strong signal for each.
# We group into 3 meaningful buckets that matter for a dating app.

positive = ['Mutual Match', 'Instant Match', 'Date Happened', 'Relationship Formed']
negative = ['Ghosted', 'Blocked', 'Catfished']
neutral  = ['One-sided Like', 'Chat Ignored', 'No Action']

def group_outcome(outcome):
    if outcome in positive: return 'Positive'
    if outcome in negative: return 'Negative'
    return 'Neutral'

df['match_group'] = df['match_outcome'].apply(group_outcome)
print("Class distribution:")
print(df['match_group'].value_counts())

# WHY: 10-class problem had ~10% accuracy (same as random).
# Grouping into 3 meaningful classes makes the problem learnable
# and more useful for real dating app decisions.

# ── STEP 3: Preprocessing ───────────────────────────────────
from sklearn.preprocessing import LabelEncoder, StandardScaler
from collections import Counter

# Drop redundant cols
df.drop(columns=['app_usage_time_label', 'swipe_right_label', 'match_outcome'], inplace=True)

# Fix smart quotes
df['education_level'] = df['education_level'].str.replace('\u2019', "'", regex=False)
df['education_level'] = df['education_level'].str.replace('\u2018', "'", regex=False)

# Interest tags
df['interest_count'] = df['interest_tags'].apply(lambda x: len(x.split(',')))
all_interests = []
for tags in df['interest_tags']:
    all_interests.extend([t.strip() for t in tags.split(',')])
top_interests = [i for i, _ in Counter(all_interests).most_common(10)]
for interest in top_interests:
    col_name = 'interest_' + interest.lower().replace(' ', '_').replace('-', '_')
    df[col_name] = df['interest_tags'].apply(lambda x: 1 if interest in x else 0)
df.drop(columns=['interest_tags'], inplace=True)

# Ordinal encoding
education_order = ['No Formal Education','High School','Diploma',"Associate's","Bachelor's",'MBA',"Master's",'Postdoc','PhD']
income_order = ['Very Low','Low','Lower-Middle','Middle','Upper-Middle','High','Very High']
df['education_level'] = df['education_level'].map({v: i for i, v in enumerate(education_order)})
df['income_bracket'] = df['income_bracket'].map({v: i for i, v in enumerate(income_order)})

# One-hot encoding
df = pd.get_dummies(df, columns=['gender','sexual_orientation','location_type','swipe_time_of_day'], drop_first=True)

# Scale numerics
numeric_cols = ['app_usage_time_min','swipe_right_ratio','likes_received',
                'mutual_matches','profile_pics_count','bio_length',
                'message_sent_count','emoji_usage_rate','last_active_hour','interest_count']
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# Save updated scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# ── STEP 4: Encode Target ───────────────────────────────────
le = LabelEncoder()
df['target'] = le.fit_transform(df['match_group'])
print("\nEncoded classes:", list(le.classes_))

with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# ── STEP 5: Train/Test Split ────────────────────────────────
X = df.drop(columns=['match_group', 'target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── STEP 6: Train Random Forest ─────────────────────────────
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
model.fit(X_train, y_train)
print("Training complete!")

# ── STEP 7: Evaluate ────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='macro')

print(f"\n{'='*40}")
print(f"  Accuracy:       {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Macro F1 Score: {f1:.4f}")
print(f"{'='*40}")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── STEP 8: Feature Importance ──────────────────────────────
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 15 Most Important Features:")
print(feature_importance.head(15).to_string(index=False))

# ── STEP 9: Save Model ──────────────────────────────────────
with open('models/model.pkl', 'wb') as f:
    pickle.dump(model, f)

feature_cols = X.columns.tolist()
with open('models/feature_cols.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

with open('models/numeric_cols.pkl', 'wb') as f:
    pickle.dump(numeric_cols, f)

print("\n✅ Saved: models/model.pkl")
print("✅ Saved: models/feature_cols.pkl")
print("✅ Saved: models/label_encoder.pkl")
print("✅ Saved: models/scaler.pkl")
print("✅ Saved: models/numeric_cols.pkl")