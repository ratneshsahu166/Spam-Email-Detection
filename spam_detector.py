"""Spam email detection with TF-IDF, Multinomial Naive Bayes and Linear SVM.

Install:  pip install pandas scikit-learn nltk
Run:      python spam_detector.py spam.csv      (CSV with columns: label,text)
          python spam_detector.py               (tiny built-in demo data)
"""
import re
import sys

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

stemmer = PorterStemmer()


def preprocess(text):
    """Lowercase, mark links/money, tokenize, drop stop words, stem."""
    text = text.lower()
    # Links and amounts are strong spam/phishing clues, so keep them as tokens
    text = re.sub(r"(https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"[$£€₹]\s?\d[\d,]*", " moneytoken ", text)
    tokens = re.findall(r"[a-z]+", text)
    return [stemmer.stem(t) for t in tokens
            if len(t) > 1 and t not in ENGLISH_STOP_WORDS]


def load_data(path=None):
    if path:
        df = pd.read_csv(path, encoding="latin-1")
        # The popular Kaggle SMS spam file names its columns v1 and v2
        df = df.rename(columns={"v1": "label", "v2": "text"})
    else:
        spam = [
            "Congratulations! You won $1000. Claim your prize now http://win.example",
            "URGENT: your account is suspended, verify your password at www.bank.example",
            "Limited offer! Buy one get one free, shop today",
            "You are selected for a free vacation, click to claim",
            "Cheap loans approved instantly, apply now",
            "Exclusive discount just for you, 70% off, order now",
            "Verify your login immediately or your account will be locked",
            "Earn ₹50000 weekly from home, register free",
        ]
        ham = [
            "Can we move tomorrow's meeting to 3 pm?",
            "Please find attached the project report for review",
            "Are you coming home for dinner tonight?",
            "The lecture notes are uploaded on the portal",
            "Thanks for your help with the assignment",
            "Let's have lunch on Friday if you are free",
            "Your code review comments have been addressed",
            "Happy birthday, hope you have a great year",
        ]
        df = pd.DataFrame({"label": ["spam"] * len(spam) + ["ham"] * len(ham),
                           "text": spam + ham})
    df = df[["label", "text"]].dropna().drop_duplicates()
    df["label"] = df["label"].str.strip().str.lower()
    return df


def build(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=preprocess, sublinear_tf=True)),
        ("clf", classifier),
    ])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    df = load_data(path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25,
        stratify=df["label"], random_state=42)

    models = {
        "Naive Bayes": build(MultinomialNB(alpha=0.1)),
        "Linear SVM": build(LinearSVC(class_weight="balanced")),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        print(f"\n===== {name} =====")
        print(classification_report(y_test, pred, zero_division=0))
        print("Confusion matrix (rows = actual, order: ham, spam)")
        print(confusion_matrix(y_test, pred, labels=["ham", "spam"]))

    if not path:
        print("\nDemo data is far too small for meaningful scores.")

    print("\nType an email to classify (blank line to quit).")
    while True:
        try:
            msg = input("> ").strip()
        except EOFError:
            break
        if not msg:
            break
        for name, model in models.items():
            print(f"  {name}: {model.predict([msg])[0]}")


if __name__ == "__main__":
    main()
