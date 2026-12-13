"""Fake news detector: SVM (TF-IDF) first, Gemini LLM for uncertain or claim-heavy posts.

Run:  export GEMINI_API_KEY=your_key   (Windows: set GEMINI_API_KEY=your_key)
      python app.py
"""
import json, os, re, time
import joblib
import google.generativeai as genai
import gradio as gr

svm = joblib.load("models/svm_model.joblib")
tfidf = joblib.load("models/tfidf_vectorizer.joblib")

genai.configure(api_key=os.environ["GEMINI_API_KEY"])  # key comes from the environment, never hard-coded
llm = genai.GenerativeModel("gemini-3.5-flash")

CLAIM_WORDS = ["study", "confirm", "cure", "cures", "causes", "ban", "banned",
               "announced", "proves", "shows", "scientists", "researchers", "doctors"]

def clean(t):
    t = re.sub(r"^.*?\(reuters\)\s*-?\s*", "", t, flags=re.I)
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"[^a-z\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def svm_score(post):
    return float(svm.decision_function(tfidf.transform([clean(post)]))[0])

def llm_verify(post):
    prompt = f"""You are a careful fact-checking assistant.
Judge whether this social media post is likely REAL (plausible, consistent with known facts)
or FAKE (false, misleading, or a known hoax). If you cannot judge without live data
(such as tomorrow's weather or today's local events), answer UNCERTAIN.
Do not guess. Return only JSON: {{"verdict": "REAL" or "FAKE" or "UNCERTAIN", "reason": "one short sentence"}}

Post: {post}"""
    r = llm.generate_content(prompt, generation_config={"response_mime_type": "application/json", "temperature": 0})
    return json.loads(r.text)

def hybrid_predict(post, threshold=1.0):
    s = svm_score(post)
    if abs(s) >= threshold and not any(w in post.lower() for w in CLAIM_WORDS):
        return {"stage": "ML", "verdict": "REAL" if s > 0 else "FAKE", "score": round(s, 2), "reason": "Confident SVM score"}
    out = llm_verify(post)
    out.update({"stage": "ML + LLM", "score": round(s, 2)})
    time.sleep(2)  # stay under the free-tier rate limit
    return out

def check(post):
    if not post.strip():
        return "Enter a post", "", "", ""
    r = hybrid_predict(post)
    return r["verdict"], str(r["score"]), r["stage"], r["reason"]

demo = gr.Interface(
    fn=check,
    inputs=gr.Textbox(lines=3, label="Paste a social media post"),
    outputs=[gr.Textbox(label="Verdict"), gr.Textbox(label="SVM score"),
             gr.Textbox(label="Handled by"), gr.Textbox(label="Reason")],
    title="Fake News Detector: ML + LLM",
)

if __name__ == "__main__":
    demo.launch()
