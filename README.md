# Spark AI - Dating Match Predictor

A machine learning web app that predicts dating match outcomes based on user profile and behavioural data. Built as part of an AI/Backend Engineer evaluation assignment.

Live app: https://dating-match-predictor-by-nandish-dave.streamlit.app

---

## What this project does

The app takes a user profile as input (gender, education, interests, app usage patterns, messaging behaviour etc.) and predicts whether their match outcome is likely to be Positive, Neutral, or Negative. After the prediction, an AI layer generates a short natural language explanation of why that outcome was predicted based on the user's behaviour signals.

---

## Project structure

```
dating-match-predictor/
├── data/
│   ├── dating_dataset.csv
│   └── processed_data.csv
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── feature_cols.pkl
│   └── numeric_cols.pkl
├── task1_preprocessing.py
├── task2_training.py
├── app.py
├── requirements.txt
├── task4_research_note.md
└── README.md
```

---

## How to run locally

Clone the repo and install dependencies:

```bash
git clone https://github.com/YOUR_USERNAME/dating-match-predictor.git
cd dating-match-predictor
pip install -r requirements.txt
```

Create a .env file and add your Groq API key:

```
GROQ_API_KEY=your_key_here
```

Run preprocessing and training first (only needed once):

```bash
python task1_preprocessing.py
python task2_training.py
```

Then launch the app:

```bash
streamlit run app.py
```

---

## Task summary

Task 1 covers data preprocessing. The raw dataset had 19 columns and 50,000 rows. Steps included dropping redundant label columns, fixing encoding issues with smart quotes in categorical values, engineering features from interest tags, applying ordinal encoding to education and income, one-hot encoding nominal columns, and scaling numeric features with StandardScaler.

Task 2 covers model training. A Random Forest Classifier was chosen because it handles mixed feature types well, gives feature importance scores for explainability, and does not require extensive hyperparameter tuning to produce reasonable results. The original 10 class problem gave around 10% accuracy (same as random guessing) because the dataset appears synthetically generated with no real signal. Grouping outcomes into 3 classes (Positive, Neutral, Negative) brought accuracy to around 35% with a macro F1 of 0.33.

Task 3 is the live app. It was built with Streamlit and deployed on Streamlit Cloud. The AI integration uses Groq (Llama 3) to generate a natural language explanation of each prediction based on the user's behavioural inputs. A rule based fallback is included if the API call fails.

Task 4 is the research note. It covers the weaknesses of the current pipeline, how the algorithm and AI layer could be improved with more time and resources, and one thing that would be done differently from the start.

---

## Model details

Algorithm: Random Forest Classifier
Classes: Positive, Neutral, Negative
Training rows: 40,000
Test rows: 10,000
Accuracy: 35.36%
Macro F1: 0.33
Total features: 44

Top features by importance: bio length, app usage time, likes received, swipe right ratio, messages sent, emoji usage rate, mutual matches, last active hour.

---

## Why accuracy is low

The dataset was provided as part of the assignment and appears to be synthetically generated. Feature importances are spread almost uniformly across all 44 columns with no feature standing out as strongly predictive. This is a known characteristic of randomly generated tabular data. The research note in task4_research_note.md covers this in detail along with how a real world dataset would change the results significantly.

---

## Dependencies

streamlit, scikit-learn, pandas, numpy, groq, python-dotenv

---

Built by Nandish Dave, April 2026