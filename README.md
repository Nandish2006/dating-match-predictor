# 💗 Spark AI - Dating Match Predictor

A machine learning powered web app that predicts dating match outcomes based on user profile and behavioural data. Built as part of an AI/Backend Engineer evaluation assignment.

---

## 🚀 Live Demo

👉 [Click here to open the app](#) ← replace with your Streamlit link

---

## 📋 Assignment Tasks

| Task | Description | Status |
|------|-------------|--------|
| Task 1 | Data Preprocessing & EDA | ✅ Done |
| Task 2 | Model Training & Evaluation | ✅ Done |
| Task 3 | Live App with AI Integration | ✅ Done |
| Task 4 | Research & Improvement Plan | ✅ Done |

---

## 🗂️ Project Structure

```
dating-match-predictor/
├── data/
│   ├── dating_dataset.csv        # Original dataset
│   └── processed_data.csv        # Preprocessed dataset
├── models/
│   ├── model.pkl                 # Trained Random Forest model
│   ├── scaler.pkl                # StandardScaler
│   ├── label_encoder.pkl         # Target label encoder
│   ├── feature_cols.pkl          # Feature column order
│   └── numeric_cols.pkl          # Numeric column list
├── task1_preprocessing.py        # Task 1: Data preprocessing code
├── task2_training.py             # Task 2: Model training code
├── app.py                        # Task 3: Streamlit app
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## ⚙️ How to Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/Nandish2006/dating-match-predictor.git
cd dating-match-predictor
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Add your Groq API key**

Create a `.env` file in the root folder:
```
GROQ_API_KEY=your_groq_api_key_here
```

**4. Run preprocessing and training**
```bash
python task1_preprocessing.py
python task2_training.py
```

**5. Launch the app**
```bash
streamlit run app.py
```

---

## 🧠 Model Details

| Item | Detail |
|------|--------|
| Algorithm | Random Forest Classifier |
| Target | 3-class: Positive / Neutral / Negative |
| Training size | 40,000 rows |
| Test size | 10,000 rows |
| Accuracy | ~35% |
| Macro F1 | ~0.33 |
| Features | 44 engineered features |

**Why Random Forest?**
Random Forest handles mixed numeric and categorical features well, provides feature importance scores for explainability, and is robust to outliers  making it ideal for this multi-class dating match prediction problem.

**Why 3 classes instead of 10?**
The original 10-class problem yielded ~10% accuracy (equivalent to random chance), indicating the dataset lacks strong discriminative signal at that granularity. Grouping outcomes into Positive, Neutral, and Negative makes the problem learnable and more actionable for a real dating app.

---

## 🤖 AI Integration

The app uses **Groq API (Llama 3)** to generate a natural language explanation of each match prediction. The explanation is based on the user's behavioural signals such as app usage time, messaging frequency, mutual matches, and profile completeness. A rule-based fallback is included if the API is unavailable.

---

## 📊 Top Predictive Features

1. Bio length
2. App usage time
3. Likes received
4. Swipe right ratio
5. Messages sent
6. Emoji usage rate
7. Mutual matches
8. Last active hour

---

## 🔍 Task 4 - Weaknesses & Improvements

**Biggest weaknesses:**
- Dataset appears synthetically generated with no strong correlation between features and match outcomes  this is the root cause of low accuracy
- Single-user features only; no pairwise compatibility modelling between two users
- No temporal features (how behaviour changes over time)

**How to improve:**
- Use real behavioral data from actual users
- Build a pairwise model that compares two user profiles directly
- Add NLP analysis of bio text using sentence embeddings
- Use collaborative filtering to find users similar to successful matches
- Try gradient boosting (XGBoost/LightGBM) or a small neural network

**AI layer improvements:**
- Use a fine-tuned model trained on real dating conversations
- Add profile bio analysis using NLP embeddings
- Generate personalised improvement suggestions per user

**One thing I'd do differently:**
Start with exploratory correlation analysis before modelling  if features show near-zero correlation with the target, no model will perform well regardless of complexity.

---

## 👨‍💻 Author

Built with ❤️ for the AI/Backend Engineer evaluation round.

---

## 📄 License

© 2025 Spark AI Technologies Pvt. Ltd. All rights reserved.