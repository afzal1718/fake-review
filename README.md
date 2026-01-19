Fake Review Detection System

AI · NLP · Machine Learning · Web Scraping

An intelligent system that automatically detects fake and misleading reviews on e-commerce platforms using a hybrid AI approach combining 
Machine Learning, NLP, rule-based analysis, and Selenium-based web scraping.

🔍 Overview

Fake reviews manipulate customer decisions and reduce trust in online platforms.
This project detects fake reviews by scraping real-time reviews, analyzing textual patterns using NLP, and classifying them using a trained ML model.

Each review is labeled as:

✅ Trusted

⚠️ Suspicious

❌ Fake

🎯 Motivation

Fake reviews impact purchasing decisions

Manual detection is unreliable

Existing systems lack transparency

Need for an automated & intelligent solution

✨ Features

🔗 Product URL–based analysis

🕷️ Automated review scraping (Selenium)

🧠 NLP-based text understanding (TF-IDF)

🤖 Machine Learning classification (Random Forest)

📏 Behavioral rule-based checks

⚡ Real-time results with trust indicators

🎨 Simple, interactive frontend

🛠️ Tech Stack
Frontend:
HTML
CSS
JavaScript

Backend:
Python
Flask
Flask-CORS
Web Scraping
Selenium
ChromeDriver
WebDriver Manager
Machine Learning & NLP
Scikit-learn
TF-IDF Vectorizer
Random Forest Classifier
NumPy
Joblib

🔄 System Workflow
User → Product URL
↓

Selenium Web Scraper
↓

Review Extraction
↓

NLP Processing (TF-IDF + Features)
↓

ML Classification
↓

Fake / Suspicious / Trusted

🤖 Machine Learning Approach

Vectorization: TF-IDF converts text to numerical features

Feature Engineering:

Word count

Exclamation mark frequency

Capital letter ratio

Model Used: Random Forest Classifier

Model Storage: Serialized using Joblib (.pkl)

🛡️ Rule-Based Detection

In addition to ML, reviews are flagged using:

Duplicate review detection
Excessive punctuation (!!!)
Overuse of capital letters
Very short / very long reviews
Spam keywords
Lack of personal experience
This hybrid approach improves accuracy and interpretability.

📁 Project Structure
fake-review-detection/
│
├── app.py                # Flask backend
├── train_model.py        # ML model training
├── fake_review_model.pkl # Trained model
├── index.html            # Frontend
├── requirements.txt
└── README.md

⚙️ Installation & Setup
1️⃣ Install Dependencies
pip install flask flask-cors selenium webdriver-manager scikit-learn joblib numpy

▶️ How to Run
2️⃣ Train the Model
python train_model.py

3️⃣ Start Backend Server
python app.py

4️⃣ Open Frontend

Open index.html in browser
OR visit: http://127.0.0.1:5000

🚀 Future Scope

Deep learning models (LSTM / BERT)

Multi-platform scraping support

Database integration

Fake reviewer network detection

Browser extension for real-time detection

conclusion

This project demonstrates how AI, NLP, and automation can be effectively combined to solve real-world problems. 
The Fake Review Detection System enhances trust in online platforms by identifying deceptive reviews with high accuracy and transparency.


Developed by: [afzal]
Domain: AI / ML / NLP / Web Scraping
