# ============================================================
# TASK 1: Data Preprocessing
# Dating App Match Prediction
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from collections import Counter
import pickle
import os

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# ── STEP 1: Load Data ──────────────────────────────────────
df = pd.read_csv('data/dating_dataset.csv')
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

# WHY: Always check shape and columns first to understand what we're working with.

# ── STEP 2: Drop Redundant Columns ─────────────────────────
# app_usage_time_label is just a text version of app_usage_time_min
# swipe_right_label is just a text version of swipe_right_ratio
# These give no NEW information — keeping them causes data leakage + noise

redundant_cols = ['app_usage_time_label', 'swipe_right_label']
df.drop(columns=redundant_cols, inplace=True)
print("\nAfter dropping redundant cols:", df.shape)

# ── STEP 3: Fix Smart Quotes in Text Columns ────────────────
# Dataset uses curly/smart quotes (') instead of straight quotes (')
# This causes mapping failures — fix by normalizing all quotes

df['education_level'] = df['education_level'].str.replace('\u2019', "'", regex=False)
df['education_level'] = df['education_level'].str.replace('\u2018', "'", regex=False)

# WHY: Invisible character difference causes map() to return NaN for those rows.

# ── STEP 4: Feature Engineering — Interest Tags ─────────────
df['interest_count'] = df['interest_tags'].apply(lambda x: len(x.split(',')))

all_interests = []
for tags in df['interest_tags']:
    all_interests.extend([t.strip() for t in tags.split(',')])

top_interests = [i for i, _ in Counter(all_interests).most_common(10)]
print("\nTop 10 interests:", top_interests)

for interest in top_interests:
    col_name = 'interest_' + interest.lower().replace(' ', '_').replace('-', '_')
    df[col_name] = df['interest_tags'].apply(lambda x: 1 if interest in x else 0)

df.drop(columns=['interest_tags'], inplace=True)

# WHY: Binary flags let model learn which specific interests predict matches.

# ── STEP 5: Encode Categorical Columns ──────────────────────
education_order = [
    'No Formal Education',
    'High School',
    'Diploma',
    "Associate's",
    "Bachelor's",
    'MBA',
    "Master's",
    'Postdoc',
    'PhD'
]

income_order = [
    'Very Low',
    'Low',
    'Lower-Middle',
    'Middle',
    'Upper-Middle',
    'High',
    'Very High'
]

edu_map = {v: i for i, v in enumerate(education_order)}
inc_map = {v: i for i, v in enumerate(income_order)}

df['education_level'] = df['education_level'].map(edu_map)
df['income_bracket'] = df['income_bracket'].map(inc_map)

# WHY: PhD > Master's > Bachelor's is a real order. Ordinal encoding respects that.

nominal_cols = ['gender', 'sexual_orientation', 'location_type', 'swipe_time_of_day']
df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)

# WHY: No order between Male/Female/Non-binary — one-hot keeps them equal.

# ── STEP 6: Encode Target Column ────────────────────────────
le = LabelEncoder()
df['match_outcome_encoded'] = le.fit_transform(df['match_outcome'])
print("\nTarget classes:", list(le.classes_))

with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

df.drop(columns=['match_outcome'], inplace=True)

# ── STEP 7: Scale Numeric Features ──────────────────────────
numeric_cols = ['app_usage_time_min', 'swipe_right_ratio', 'likes_received',
                'mutual_matches', 'profile_pics_count', 'bio_length',
                'message_sent_count', 'emoji_usage_rate', 'last_active_hour',
                'interest_count']

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# WHY: StandardScaler brings all numeric cols to mean=0, std=1.
# Without scaling, large-value columns dominate the model unfairly.

# ── STEP 8: Final Check ─────────────────────────────────────
print("\n✅ Final dataset shape:", df.shape)
print("Null check:", df.isnull().sum().sum(), "nulls")
print("\nTarget distribution:")
print(df['match_outcome_encoded'].value_counts().sort_index())

df.to_csv('data/processed_data.csv', index=False)

with open('models/numeric_cols.pkl', 'wb') as f:
    pickle.dump(numeric_cols, f)

print("\n✅ Saved: data/processed_data.csv")
print("✅ Saved: models/label_encoder.pkl")
print("✅ Saved: models/scaler.pkl")
print("✅ Saved: models/numeric_cols.pkl")