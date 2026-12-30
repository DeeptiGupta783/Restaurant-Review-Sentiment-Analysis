
import streamlit as st
import pickle
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load model and vectorizer
with open('sentiment_model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('vectorizer.pkl', 'rb') as file:
    vectorizer = pickle.load(file)

# Text preprocessing
stemmer = PorterStemmer()

stop_words = ENGLISH_STOP_WORDS - {
    'not', 'no', 'never', 'nothing', 'nor'
}

def clean_text(text):
    text = text.lower()
    text = text.replace("’", "'")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r'[^a-z ]', ' ', text)

    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [stemmer.stem(word) for word in words]

    return ' '.join(words)

# Streamlit interface
st.title("Restaurant Review Sentiment Analysis")

st.write("Enter a restaurant review to predict its sentiment.")

with st.form("review_form", clear_on_submit=True):
    review = st.text_area("Enter your review")
    predict = st.form_submit_button("Predict")

if predict:
    cleaned = clean_text(review)

    if cleaned:
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector).max()

        if prediction == 1:
            st.success("Positive Review 😊")
        else:
            st.error("Negative Review 😞")

        st.write(f"Prediction Probability: {probability:.2%}")

    else:
        st.warning("Please enter a meaningful review.")
