from flask import Flask, render_template, request
import joblib
import re
import nltk
import pandas as pd
import os

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)

# =========================
# LOAD MODEL & VECTORIZER
# =========================
model = joblib.load("model/mnb_model.pkl")
tfidf = joblib.load("model/tfidf.pkl")

# =========================
# LOAD CLASSIFICATION REPORT (IMPORTANT FIX)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(BASE_DIR, "static", "classification_report.csv")

try:
    report_df = pd.read_csv(REPORT_PATH, index_col=0)
    report_html = report_df.round(2).to_html(border=0)
    print("✅ Classification report loaded successfully")
except Exception as e:
    print("❌ Error loading classification report:", e)
    report_html = None

# =========================
# TEXT PREPROCESSING
# =========================
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [
        lemmatizer.lemmatize(w)
        for w in words
        if w not in stop_words and len(w) > 2
    ]
    return " ".join(words)

# =========================
# ROUTE
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        job_text = request.form["job_description"]

        cleaned = clean_text(job_text)
        vector = tfidf.transform([cleaned])

        pred = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0][1]

        prediction = "Fake Job" if pred == 1 else "Real Job"
        confidence = round(prob * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        report_table=report_html   # ✅ THIS WAS MISSING
    )

if __name__ == "__main__":
    app.run(debug=True)
