from flask import Flask, request, jsonify
from flask_cors import CORS
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options
from textblob import TextBlob  # ✅ Sentiment analysis
import joblib  # ✅ Load AI model
import time

# Load the pre-trained fake review detection model
ml_model = joblib.load("fake_review_model.pkl")

app = Flask(__name__)
CORS(app)  # Allow frontend to communicate with backend

# Function to scrape reviews using Selenium
def scrape_reviews(product_url):

    try:
        options = Options()
        options.add_argument("--headless")  # No UI
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
        driver.get(product_url)
        time.sleep(8)  # Wait for reviews to load

        review_elements = driver.find_elements("css selector", "span[data-hook='review-body']")
        reviews = [review.text.strip() for review in review_elements]

        driver.quit()
        return reviews if reviews else ["No reviews found"]
    
    except Exception as e:
        return {"error": str(e)}

# Function to check if a review is a duplicate
def check_review(review):
    # Rule-based detection (basic checks)
    spam_words = ["buy now", "best deal", "limited offer", "huge discount"]
    excessive_caps = sum(1 for c in review if c.isupper()) / len(review) > 0.5  # Over 50% caps
    sentiment = TextBlob(review).sentiment.polarity  # Sentiment analysis
    contains_spam = any(word in review.lower() for word in spam_words)
    
    # AI model prediction (ML-based detection)
    ai_prediction = ml_model.predict([review])[0]  # Fake (1) or Genuine (0)
    
    # Final Decision: If either AI OR rule-based detects fake, mark as ❌ Fake
    if ai_prediction == 1 or contains_spam or excessive_caps or abs(sentiment) > 0.8:
        return "❌ Fake"
    return "✅ Trusted"

# API endpoint for review analysis
@app.route('/detect', methods=['POST'])
def detect_review():
    data = request.json
    product_url = data.get("product_url")

    if not product_url:
        return jsonify({"error": "product URL"}), 400

    scraped_data = scrape_reviews(product_url)

    if "error" in scraped_data:
        return jsonify({"error": scraped_data["error"]}), 500

    analyzed_reviews = [{"review": r, "trust_indicator": check_review(r)} for r in scraped_data]

    return jsonify({"reviews": analyzed_reviews})

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)