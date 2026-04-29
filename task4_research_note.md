# Task 4 - Research and Improvement Plan

Project: Spark AI, Dating Match Predictor
Model: Random Forest Classifier (3 class)
Dataset: 50,000 synthetic dating records

---

## 1. Biggest Weaknesses of the Model and Pipeline

The single biggest problem is the dataset itself. After running the preprocessing and looking at feature importances, it became clear that no feature has a strong correlation with the match outcome. Every class has roughly equal representation (around 5,000 rows each) and the importances are spread almost evenly across all 44 features. This strongly suggests the data was randomly generated rather than collected from real users. A model simply cannot learn meaningful patterns from random data, which is exactly why we ended up at 35% accuracy on a 3 class problem where random guessing would give 33%.

The second weakness is that our model only looks at one user at a time. Real dating app matching is about two people, not one. Whether two users are compatible depends on how their profiles interact with each other, their shared interests, communication styles, and complementary traits. A single user model cannot capture any of that.

We also lost a lot of detail when we collapsed the original 10 outcome classes into 3. Ghosted and Blocked are very different outcomes, especially for a safety focused product, but both ended up in the Negative bucket. The granularity was sacrificed to make the model learnable, which was the right call given the data, but it is still a real limitation.

Finally, all features are treated as static. There is no sense of how user behaviour changes over time. Someone who has been inactive for weeks but suddenly became very active is a completely different signal than someone with consistent moderate usage, and our model treats them the same.

---

## 2. How I Would Improve the Matching Algorithm

The first and most impactful change would be using real data. Actual user interaction logs, swipe history, message response rates, conversation length, and unmatching patterns would give the model genuine signal to learn from. Everything else is secondary to this.

After that, I would move toward a pairwise model. Instead of predicting one user's outcome in isolation, the model would take two user profiles as input and predict whether that specific pair is compatible. This is closer to how platforms like Hinge actually think about matching.

For feature engineering, I would add NLP on the bio text. Right now we only track bio length in characters. Running sentence embeddings on the actual text and measuring similarity between two users bios would give the model real semantic information rather than just a count.

On the model side, I would try XGBoost or LightGBM. These tend to outperform Random Forest on tabular data because they learn iteratively from errors. With real data they would likely perform significantly better.

I would also explore collaborative filtering as a second layer on top of the main model. Finding users who are similar to historically successful matches and recommending based on that pattern is a well proven approach in recommendation systems.

---

## 3. How I Would Improve the AI Layer

Right now the AI layer sends user stats to a general purpose LLM and asks it to explain the prediction. This works but it is quite generic. The explanations are mostly about engagement metrics rather than anything specific to the person.

A better approach would be to do NLP on both users bios and generate an explanation of why they might or might not be compatible based on actual profile content, shared values, or life goals mentioned in the bio. That would feel much more personalised and useful.

I would also make the suggestions more specific. Instead of saying add more photos, the AI could look at exactly which aspects of the profile are weakest compared to users with similar demographics who got positive outcomes, and give targeted advice based on that.

Streaming the response word by word instead of showing it all at once after a loading delay would also improve the experience. It feels more natural and keeps users engaged while waiting.

---

## 4. One Thing I Would Do Differently

I would run a proper correlation analysis before writing any model code.

Before preprocessing, encoding, scaling, or selecting a model, I would plot the correlation between every feature and the target variable. A simple heatmap and a few distribution plots would have shown within minutes that this dataset has almost no predictive signal. That would have saved a lot of time and also shaped the approach differently from the start.

The lesson I take from this is that data quality analysis is not optional and is not something you do after the model underperforms. It has to come first. A well tuned model on bad data is still a bad model, and no amount of feature engineering or hyperparameter tuning will fix a dataset that has no real signal in it.

---

Submitted as part of the AI Backend Engineer Evaluation Round, April 2026