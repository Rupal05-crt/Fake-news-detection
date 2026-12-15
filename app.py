
# Fake News Detection application using Streamlit, SVM and Gemini
import json
import os
import re
import time
import joblib
import streamlit as st
import google.generativeai as genai

# Load the trained model and TF-IDF vectorizer
svm = joblib.load("models/svm_model.joblib")
tfidf = joblib.load("models/tfidf_vectorizer.joblib")

# Load Gemini API key
api_key = os.environ.get("GEMINI_API_KEY")

try:
    api_key = api_key or st.secrets.get("GEMINI_API_KEY")
except Exception:
    pass

llm = None

if api_key:
    genai.configure(api_key=api_key)
    llm = genai.GenerativeModel("gemini-3.5-flash")

CLAIM_WORDS = [
    "study", "confirm", "cure", "cures", "causes", "ban",
    "banned", "announced", "proves", "shows", "scientists",
    "researchers", "doctors"
]

def clean(t):
    t = re.sub(r"^.*?\(reuters\)\s*-?\s*", "", t, flags=re.I)
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"[^a-z\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def svm_score(post):
    return float(svm.decision_function(tfidf.transform([clean(post)]))[0])

def llm_verify(post):
    if llm is None:
        return {
            "verdict": "UNCERTAIN",
            "reason": "Gemini API key is not configured."
        }

    prompt = f"""You are a careful fact-checking assistant.
Judge whether this social media post is likely REAL or FAKE.
If you cannot judge without live data, answer UNCERTAIN.
Do not guess.
Return only JSON:
{{"verdict": "REAL" or "FAKE" or "UNCERTAIN",
"reason": "one short sentence"}}

Post: {post}"""

    response = llm.generate_content(
        prompt,
        generation_config={
            "response_mime_type": "application/json",
            "temperature": 0
        }
    )

    return json.loads(response.text)

def hybrid_predict(post, threshold=1.0):
    score = svm_score(post)

    if abs(score) >= threshold and not any(
        word in post.lower() for word in CLAIM_WORDS
    ):
        return {
            "stage": "ML",
            "verdict": "REAL" if score > 0 else "FAKE",
            "score": round(score, 2),
            "reason": "Confident SVM score"
        }

    result = llm_verify(post)
    result.update({
        "stage": "ML + LLM",
        "score": round(score, 2)
    })

    time.sleep(2)
    return result

# Streamlit interface
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Fake News Detector")
st.subheader("Machine Learning + Gemini AI")
st.write("Check whether a social media post is likely to be fake or real.")

post = st.text_area(
    "Paste a social media post",
    height=150,
    placeholder="Enter news or a social media claim here..."
)

if st.button("Verify News", type="primary"):
    if not post.strip():
        st.warning("Please enter a post first.")

    else:
        with st.spinner("Analyzing the post..."):
            try:
                result = hybrid_predict(post)

                st.subheader("Verification Results")
                st.write("**Verdict:**", result["verdict"])
                st.write("**SVM Score:**", result["score"])
                st.write("**Handled by:**", result["stage"])
                st.write("**Reason:**", result["reason"])

            except Exception as e:
                st.error(f"An error occurred: {e}")


