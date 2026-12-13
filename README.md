# Fake News Detection on Social Media (ML + LLM)

A hybrid detector: a TF-IDF + Linear SVM classifier screens posts, and a Gemini LLM verifies the uncertain or claim-heavy ones, returning a verdict (REAL / FAKE / UNCERTAIN) with a reason.

## Dataset
ISOT Fake and Real News (Kaggle). 44,898 articles, 39,071 after cleaning (duplicates, empty rows, URLs, symbols; the "(Reuters)" tag and the `subject`/`date` columns were removed because they leak the label). Download `Fake.csv` and `True.csv` into `data/` (they are not stored in this repo).

## Method
1. Clean text and save `cleaned_data.csv`
2. Stratified **4:1 split** (31,256 train / 7,815 test, `random_state=42`)
3. TF-IDF (5,000 features, fit on train only)
4. Compare Logistic Regression, Naive Bayes, Linear SVM, Random Forest
5. 5-fold cross-validation and GridSearchCV on the training set only; final evaluation once on the test set
6. Hybrid layer: SVM first, Gemini for uncertain or claim-heavy posts

## Results (test set, 7,815 articles)
| Model | CV F1 | Test acc | Train acc | ROC-AUC |
|---|---|---|---|---|
| Linear SVM | 0.9881 | 0.9880 | 0.9986 | 0.9989 |
| Logistic Regression | 0.9840 | 0.9830 | 0.9885 | 0.9982 |
| Random Forest | 0.9818 | 0.9803 | 1.0000 | 0.9982 |
| Naive Bayes | 0.9418 | 0.9340 | 0.9396 | 0.9814 |

SVM confusion matrix: 3,523 TN, 57 FP (fake passed as real), 37 FN, 4,198 TP. Best `C` = 1.

## Limitations
- ISOT is easy and source-biased: the model learns writing style, not truth. On 9 hand-written social-media-style posts the SVM alone got 3 right; the hybrid got 5 of the 6 it answered and returned UNCERTAIN on 3. Nine posts is an illustration, not an error rate.
- The LLM can hallucinate and has no live data.
- A confident SVM score can still be wrong (casual but true posts).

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
