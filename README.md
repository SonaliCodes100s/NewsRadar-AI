# 📰 NewsRadar-AI

**NewsRadar** is an AI-powered Streamlit web application that detects fake news, classifies news headlines into categories, and performs sentiment analysis. This app is designed for journalists, researchers, and the general public to quickly verify news authenticity and understand its context.

---

## 🚀 Features

- ✅ **Fake News Detection** – Detect if a headline is real or fake.
- 🏷️ **Headline Category Classification** – Classifies headlines into: Politics, Business, Sports, Technology, Entertainment, Science.
- 💜 **Sentiment Analysis** – Detects Positive, Negative, or Neutral sentiment.
- 📝 **Flexible Input Methods:**
  - Manual text input
  - CSV file upload
  - URL of a news article
- 🎨 **Modern UI:** Gradient backgrounds, interactive prediction cards, and hover effects.
- 📊 **Confidence Scores:** Shows the model's confidence in predictions.

---
---

## 🎬 Demo

Check out how **NewsRadar-AI** works with the screenshots below:


![Headline Text Input](WebAppA.png)
![CSV Upload](WebAppB.png)



## 🛠️ Tech Stack

- **Language:** Python 3.8+
- **Web Framework:** Streamlit
- **Machine Learning:** scikit-learn
- **Data Handling:** pandas, numpy
- **Text Processing:** regex, TextBlob
- **Web Scraping:** newspaper3k
- **Model Serialization:** joblib

---

## 🧠 Machine Learning Models

**1. Fake News Detection**
- Model: Logistic Regression (or your chosen classifier)
- Features: TF-IDF vectors of preprocessed headline text
- Output: `0 → Fake News`, `1 → True News`
- Provides confidence scores for each prediction

**2. Headline Category Classification**
- Model: Multinomial Naive Bayes (or your chosen classifier)
- Features: TF-IDF vectors of headline text
- Output: Category index mapped to category name
- Categories: Politics, Business, Sports, Technology, Entertainment, Science

**3. Sentiment Analysis**
- Tool: TextBlob
- Polarity > 0.05 → Positive  
- Polarity < -0.05 → Negative  
- Otherwise → Neutral  

---

## 🧹 Preprocessing Steps

1. Convert text to lowercase
2. Remove special characters and extra whitespace
3. Optional: stopword removal, stemming, or lemmatization
4. Convert text into TF-IDF vectors for model input

---


---

### **4. Optional Enhancements / Future Work**
Highlight technical improvements or extensions:

- API support using **FastAPI** for serving predictions programmatically
- Batch processing for large CSV files
- Logging of predictions and errors
- Unit tests for preprocessing and prediction functions
- Model versioning using **DVC** or **Git LFS**
- Adding **multi-language support** for news headlines

---





