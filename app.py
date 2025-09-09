import streamlit as st
import joblib
import re
import pandas as pd
from newspaper import Article
from textblob import TextBlob

# ===============================
# Load Models
# ===============================
with open("fake_news_detector.pkl", "rb") as file:
    data = joblib.load(file)
    fake_model = data['model']
    fake_tfidf = data['tfidf']

with open("headline_categorization_vectorizer.pkl", "rb") as file:
    headline_vectorizer = joblib.load(file)

with open("headline_categorization_model.pkl", "rb") as file:
    headline_model = joblib.load(file)

category_map = {
    0: "Politics",
    1: "Business",
    2: "Sports",
    3: "Technology",
    4: "Entertainment",
    5: "Science"
}

# ===============================
# Preprocessing
# ===============================
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ===============================
# Prediction Functions
# ===============================
def predict_fake_real(text):
    vect_text = fake_tfidf.transform([preprocess(text)])
    pred = fake_model.predict(vect_text)[0]
    prob = fake_model.predict_proba(vect_text)[0][pred]
    return pred, prob

def predict_category(text):
    vect_text = headline_vectorizer.transform([preprocess(text)])
    return headline_model.predict(vect_text)[0]

# ===============================
# Streamlit Config + CSS
# ===============================
st.set_page_config(page_title="NewsRadar", page_icon="📰", layout="centered")

st.markdown("""
<style>
/* Animated Background */
.stApp {
    background: linear-gradient(-45deg, #a1c4fd, #c2e9fb, #d4fc79, #96e6a1);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
}
@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Title & Subtitle */
.title {
    font-size: 32px; 
    font-weight: 800; 
    color: #2c3e50; 
    text-align: center; 
    margin-bottom: 8px;
}
.subtitle {
    font-size: 18px; 
    color: #34495e; 
    text-align: center; 
    margin-bottom: 25px;
}

/* Radio buttons */
.stRadio label {
    font-size: 16px !important;
    font-weight: 600;
    color: #2c3e50 !important;
}

/* Text area */
.stTextArea textarea {
    font-size: 16px !important; 
    border-radius: 14px; 
    border: 2px solid #6c63ff; 
    padding: 12px;
    background: #fdfdfd !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}

/* Input box (URL upload, etc.) */
.stTextInput input {
    border-radius: 12px;
    border: 2px solid #6c63ff;
    padding: 8px;
    font-size: 16px;
    background: #fff;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
}

/* File uploader */
.stFileUploader div {
    border-radius: 12px;
    
    background: #fafafa;
}

/* Button - gradient style */
.stButton>button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white; 
    font-size: 18px; 
    font-weight: 700;
    border-radius: 30px; 
    padding: 10px 25px; 
    border: none;
    transition: transform 0.25s, box-shadow 0.25s, filter 0.25s;
    box-shadow: 0 6px 16px rgba(0,0,0,0.15);
}
.stButton>button:hover {
    transform: translateY(-3px) scale(1.03); 
    box-shadow: 0px 10px 30px rgba(0,0,0,0.25);
    filter: brightness(1.05);
}

/* Prediction cards */
.prediction-card {
    padding: 18px; 
    border-radius: 14px; 
    box-shadow: 0px 6px 20px rgba(0,0,0,0.15); 
    margin-bottom: 20px; 
    font-size: 16px;
    text-align: left;
}
.prediction-card.true {background: #e9fce9;}
.prediction-card.fake {background: #fdeaea;}
.prediction-card:hover {transform: translateY(-4px); transition: 0.3s;}

/* Labels */
.true-label {color: green; font-weight: bold;}
.fake-label {color: red; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# ===============================
# Title + Subtitle
# ===============================
st.markdown("<div class='title'>📰 NewsRadar (AI-Powered Fake News Detection, Category Classification & Sentiment Analysis)</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Easily check if a news headline is <b style='color:green;'>Real</b> or <b style='color:red;'>Fake</b>, explore its <b style='color:#0072ff;'>Category</b>, and analyze its <b style='color:purple;'>Sentiment</b>.</div>", unsafe_allow_html=True)

# ===============================
# Input Options
# ===============================
option = st.radio("Choose input method:", ["📝 Headline Text", "📑 Upload CSV", "🔗 Paste URL"])

# ---------- Function to generate card content ----------
def generate_card(text):
    pred_fake, pred_prob = predict_fake_real(text)
    result = "True News" if pred_fake == 1 else "Fake News"
    confidence = round(pred_prob * 100, 2)
    
    if result == "True News":
        cat_index = predict_category(text)
        category = category_map.get(int(cat_index), str(cat_index)) if isinstance(cat_index, (int, float)) else str(cat_index)
    else:
        category = "-"
    
    # Sentiment analysis
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.05:
        sentiment = "Positive"
        sentiment_color = "green"
    elif polarity < -0.05:
        sentiment = "Negative"
        sentiment_color = "red"
    else:
        sentiment = "Neutral"
        sentiment_color = "orange"
    
    card_html = f"""
        <div class='prediction-card {"true" if result=="True News" else "fake"}'>
            <b>Headline:</b> {text}<br>
            <b>Prediction:</b> <span class='{"true-label" if result=="True News" else "fake-label"}'>{result}</span> ({confidence}%)<br>
            <b>Category:</b> 🏷️ {category}<br>
            <b>Sentiment:</b> <span style='color:{sentiment_color}; font-weight:bold'>{sentiment}</span>
        </div>
    """
    return card_html

# ---- Option 1: Headline Text ----
if option == "📝 Headline Text":
    news_texts = st.text_area("📝 Enter news headlines (one per line)")
    if st.button("Check Headlines"):
        if news_texts.strip() != "":
            headlines = news_texts.split("\n")
            for i in range(0, len(headlines), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    if i + j < len(headlines):
                        col.markdown(generate_card(headlines[i + j]), unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please enter some text!")

# ---- Option 2: Upload CSV ----
elif option == "📑 Upload CSV":
    uploaded_file = st.file_uploader("📑 Upload CSV with headlines", type="csv")
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if 'headline' in df.columns:
            results, categories, sentiments, confidences = [], [], [], []
            for text in df['headline']:
                pred_fake, pred_prob = predict_fake_real(text)
                result = "True News" if pred_fake == 1 else "Fake News"
                confidence = round(pred_prob * 100, 2)
                if result == "True News":
                    cat_index = predict_category(text)
                    category = category_map.get(int(cat_index), str(cat_index)) if isinstance(cat_index, (int, float)) else str(cat_index)
                else:
                    category = "-"
                polarity = TextBlob(text).sentiment.polarity
                if polarity > 0.05:
                    sentiment = "Positive"
                elif polarity < -0.05:
                    sentiment = "Negative"
                else:
                    sentiment = "Neutral"
                
                results.append(result)
                categories.append(category)
                sentiments.append(sentiment)
                confidences.append(confidence)
            
            df['prediction'] = results
            df['category'] = categories
            df['sentiment'] = sentiments
            df['confidence_%'] = confidences
            st.dataframe(df)
        else:
            st.error("CSV must have a column named 'headline'")

# ---- Option 3: Paste URL ----
elif option == "🔗 Paste URL":
    url = st.text_input("🔗 Paste a news article URL")
    if st.button("Check URL"):
        if url.strip() != "":
            try:
                article = Article(url)
                article.download()
                article.parse()
                text = article.title
                st.markdown(generate_card(text), unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error fetching article: {e}")










