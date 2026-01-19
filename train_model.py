import joblib
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Sample Fake & Genuine Reviews Dataset
reviews = [
    ("This product is amazing! Highly recommended!", 0),
    ("BUY NOW!!! Best deal of the year!", 1),
    ("Excellent quality, very satisfied!", 0),
    ("Horrible, complete scam. Don't buy!", 1),
    ("I love it! Works perfectly.", 0),
    ("Limited offer! Get yours before stock runs out!", 1),
    ("Fantastic quality, I will buy again!", 0),
    ("Huge discount only today!!!", 1),
    ("Worst product ever. Do not waste your money!", 1),
    ("It does exactly what it promises. Great product!", 0),
]

texts, labels = zip(*reviews)

# Text Feature Extraction
def extract_features(texts):
    features = []
    for text in texts:
        word_count = len(text.split())
        exclamation_count = text.count("!")
        capital_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        features.append([word_count, exclamation_count, capital_ratio])
    return np.array(features)

# Split data
X_train, X_test, y_train, y_test = train_test_split(list(texts), labels, test_size=0.2, random_state=42)

# TF-IDF + Custom Feature Pipeline
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Extract additional features
X_train_features = extract_features(X_train)
X_test_features = extract_features(X_test)

# Concatenate Features
X_train_final = np.hstack((X_train_tfidf.toarray(), X_train_features))
X_test_final = np.hstack((X_test_tfidf.toarray(), X_test_features))

# Train ML Model (RandomForest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_final, y_train)

# Evaluate Model
y_pred = model.predict(X_test_final)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Save Model & TF-IDF Vectorizer
joblib.dump((model, tfidf), "fake_review_model.pkl")
print("✅ AI Model Trained & Saved as fake_review_model.pkl")
