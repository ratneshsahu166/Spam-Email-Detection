# Spam-Email-Detection
Spam vs ham email classifier in Python using TF-IDF, Multinomial Naive Bayes and Linear SVM.
# Spam Email Detection

Classifies messages as spam or ham (legitimate) using machine learning.

## Features
- Text preprocessing: tokenization, stop-word removal, stemming
- TF-IDF vectorization
- Multinomial Naive Bayes and Linear SVM
- Precision, recall, F1-score and confusion matrix
- Interactive testing of your own messages

## Run
```
pip install -r requirements.txt
python spam_detector.py
```

To use your own dataset (CSV with `label` and `text` columns):
```
python spam_detector.py spam.csv
```

## Limitations
The built-in demo data has only 16 messages, so its scores are not meaningful.
Phishing and promotional messages are both labelled simply as spam.
