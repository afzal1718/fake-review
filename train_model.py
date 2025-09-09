import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Fake & Genuine Review Samples
reviews = [
    ("This product is amazing! Highly recommended!", 0),
    ("BUY NOW!!! Best deal of the year!", 1),
    ("Excellent quality, very satisfied!", 0),
    ("Horrible, complete scam. Don't buy!", 1),
    ("I love it! Works perfectly.", 0),
    ("Limited offer! Get yours before stock runs out!", 1),
    ("Fantastic quality, I will buy again!", 0),
    ("Huge discount only today!!!", 1)
]

texts, labels = zip(*reviews)

# Train ML model
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(texts, labels)

# Save model
joblib.dump(model, "fake_review_model.pkl")
print("AI Model Trained & Saved as fake_review_model.pkl")
