# Fake News Detection on Social Media (ML + LLM)
A hybrid fake news detector. A TF-IDF + Linear SVM classifier screens each post, and a Gemini
large language model (LLM) verifies the uncertain or claim-heavy ones, returning a verdict
(REAL, FAKE or UNCERTAIN) with a short reason.
Live demo: https://fake-news-detection-rupal.streamlit.app/ (Free apps sleep when idle. If it says
the app is sleeping, click the wake-up button and wait about a minute.)

## Why this project?
A classifier trained on news articles can score very high and still learn only writing style and
source habits. This project builds the standard ML pipeline, shows where it fails on short socialmedia-style posts, and adds an LLM stage to handle those cases.

## Dataset
ISOT Fake and Real News (Kaggle). 44,898 articles, 39,071 after cleaning (duplicates, empty rows, URLs, symbols; the "(Reuters)" tag and the `subject`/`date` columns were removed because they leak the label). Download `Fake.csv` and `True.csv` into `data/` (they are not stored in this repo).

## Method
1. Collect and label the two files (0 = fake, 1 = real).
2. Clean: merge title and text, remove URLs, symbols and numbers, remove duplicates and
very short rows. The subject and date columns and the (Reuters) tag are removed
because they leak the label.
3. Save cleaned_data.csv and split 4:1.
4. Explore (EDA): class balance, article length, IQR outliers, top words per class.
5. Features: TF-IDF (5,000 terms, English stop words removed), fitted on the training set only.
6. Models: Logistic Regression (baseline), Naive Bayes, Linear SVM, Random Forest.
7. Validation: stratified 5-fold cross-validation and GridSearchCV on the training set only; the
test set is used once at the end.
8. Evaluation: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, train vs test gap.
9. Hybrid system: the SVM answers when its score is confident (|score| >= 1.0) and the post
has no claim words; otherwise Gemini ( gemini-3.5-flash , temperature 0, JSON output)
decides and may answer UNCERTAIN.

## Results (test set, 7,815 articles)
| Model | CV F1 | Test acc | Train acc | ROC-AUC |
|---|---|---|---|---|
| Linear SVM | 0.9881 | 0.9880 | 0.9986 | 0.9989 |
| Logistic Regression | 0.9840 | 0.9830 | 0.9885 | 0.9982 |
| Random Forest | 0.9818 | 0.9803 | 1.0000 | 0.9982 |
| Naive Bayes | 0.9418 | 0.9340 | 0.9396 | 0.9814 |

SVM confusion matrix: 3,523 TN, 57 FP (fake passed as real), 37 FN, 4,198 TP. Best `C` = 1.

## Limitations
- ISOT is easy and source-biased, so high accuracy does not show that the model understands
truth.
The classifier learns writing style and source habits.
The LLM can hallucinate, has no live data, and may give different answers across model
versions.
A confident SVM score can still be wrong, in which case the LLM is never asked.
The claim-word list is a simple heuristic, and only English text is supported.

## Run it
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # Windows: set GEMINI_API_KEY=your_key
python app.py
```
Copy `svm_model.joblib` and `tfidf_vectorizer.joblib` from the notebook output into `models/` first. Use the same scikit-learn version that trained them.

## Structure
```
data/        raw and cleaned CSVs (raw files not committed)
notebooks/   fake_news_detection.ipynb
models/      svm_model.joblib, tfidf_vectorizer.joblib
reports/     figures, report, presentation
app.py       Gradio demo
```

## Tech stack 
Python, pandas, NumPy, scikit-learn, matplotlib, joblib, Streamlit, Google Gemini API, Google
Colab, GitHub.

## Author
Rupal Samanta, BTech CSE in cloud computing, Techno India University, Dataset: Ahmed, Traore and Saad (2017), ISOT
Fake News Dataset, University of Victoria.
