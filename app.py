"""Fake news detector: SVM (TF-IDF) first, Gemini LLM for uncertain or claim-heavy posts.

Run:  export GEMINI_API_KEY=your_key   (Windows: set GEMINI_API_KEY=your_key)
      python app.py
"""
import streamlit as st
import joblib
import re
import json
import os
from google import genai
from google.genai import types

svm = joblib.load("svm_model.joblib")
tfidf = joblib.load("tfidf_vectorizer.joblib")

# Gemini setup
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

MODEL = "gemini-3.5-flash"

def clean(t):
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"[^a-zA-Z\s]", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()

CLAIM_WORDS = [
    "study", "confirm", "cure", "cures", "causes",
    "ban", "banned", "announced", "proves", "shows",
    "scientists", "researchers", "doctors"
]

def svm_score(post):
    v = tfidf.transform([clean(post)])
    return float(svm.decision_function(v)[0])

def llm_verify(post):
    prompt = f"""
    Classify this social media post as REAL, FAKE, or UNCERTAIN.
    Do not guess. Return JSON with verdict and one short reason.

    Post: {post}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0
        )
    )
    return json.loads(response.text)

def hybrid_predict(post):
    score = svm_score(post)
    has_claim = any(w in post.lower() for w in CLAIM_WORDS)

    if abs(score) >= 1.0 and not has_claim:
        return {
            "verdict": "REAL" if score > 0 else "FAKE",
            "score": round(score, 2),
            "stage": "ML",
            "reason": "Confident SVM prediction"
        }

    result = llm_verify(post)
    result.update({
        "score": round(score, 2),
        "stage": "ML + LLM"
    })
    return result

# Streamlit interface
st.set_page_config(page_title="Fake News Detector", page_icon="🔍")

st.title("🔍 Fake News Detector")
st.write("Hybrid detection using Machine Learning and Gemini AI.")

post = st.text_area("Paste a news article or social media post:")

if st.button("Check News"):
    if post.strip():
        with st.spinner("Analysing..."):
            try:
                result = hybrid_predict(post)

                st.subheader("Detection Result")
                st.write("**Verdict:**", result["verdict"])
                st.write("**SVM Score:**", result["score"])
                st.write("**Handled By:**", result["stage"])
                st.write("**Reason:**", result["reason"])

            except Exception as e:
                st.error(str(e))
    else:
        st.warning("Please enter some text.")
