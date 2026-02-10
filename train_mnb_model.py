import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt
import os
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from collections import Counter
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# =========================
# SETUP
# =========================
nltk.download('stopwords')
nltk.download('wordnet')

os.makedirs("static", exist_ok=True)
os.makedirs("model", exist_ok=True)

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset/fake_job_postings.csv")
df.fillna('', inplace=True)

# =========================
# COMBINE TEXT COLUMNS
# =========================
df['text'] = (
    df['title'] + ' ' +
    df['company_profile'] + ' ' +
    df['description'] + ' ' +
    df['requirements'] + ' ' +
    df['benefits']
)

# =========================
# PREPROCESSING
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

df['clean_text'] = df['text'].apply(clean_text)

# =========================
# TF-IDF VECTORIZATION
# =========================
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(df['clean_text'])

X = X_tfidf
y = df['fraudulent']

# =========================
# TRAIN–TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# SMOTE BALANCING
# =========================
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# =========================
# SAVE TARGET DISTRIBUTION (BEFORE SMOTE)
# =========================
target_counts = df['fraudulent'].value_counts().sort_index()

plt.figure()
plt.bar(['Real Job', 'Fake Job'], target_counts)
plt.xlabel("Job Type")
plt.ylabel("Count")
plt.title("Target Distribution (Before SMOTE)")
plt.tight_layout()
plt.savefig("static/target_distribution.png")
plt.close()

# =========================
# SAVE TARGET DISTRIBUTION (AFTER SMOTE)
# =========================
balanced_counts = Counter(y_train_balanced)

plt.figure()
plt.bar(
    ['Real Job', 'Fake Job'],
    [balanced_counts[0], balanced_counts[1]]
)
plt.xlabel("Job Type")
plt.ylabel("Count")
plt.title("Target Distribution (After SMOTE)")
plt.tight_layout()
plt.savefig("static/smote_distribution.png")
plt.close()

# =========================
# TRAIN MODEL
# =========================
model = MultinomialNB()
model.fit(X_train_balanced, y_train_balanced)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

# Save classification report (CSV)
report_dict = classification_report(
    y_test, y_pred, output_dict=True
)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv("static/classification_report.csv")

# Save confusion matrix (image)
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks([0, 1], ["Real Job", "Fake Job"])
plt.yticks([0, 1], ["Real Job", "Fake Job"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("static/confusion_matrix.png")
plt.close()

# =========================
# SAVE MODEL & VECTORIZER
# =========================
joblib.dump(model, "model/mnb_model.pkl")
joblib.dump(tfidf, "model/tfidf.pkl")

print("✅ Training complete")
print("✅ Model, vectorizer, and visualizations saved")
