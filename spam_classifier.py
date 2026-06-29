# spam_classifier.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── 1. Load Data ──────────────────────────────────────
df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print(f"Total samples: {len(df)}")
print(f"Spam: {df['label'].sum()} | Ham: {(df['label']==0).sum()}")

# ── 2. Train/Test Split ───────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], 
    test_size=0.2, 
    random_state=42
)

# ── 3. TF-IDF Vectorization ───────────────────────────
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_tf = tfidf.fit_transform(X_train)
X_test_tf  = tfidf.transform(X_test)

# ── 4. Train 3 Models ─────────────────────────────────

# Naive Bayes
nb = MultinomialNB()
nb.fit(X_train_tf, y_train)
nb_acc = accuracy_score(y_test, nb.predict(X_test_tf))

# SVM
svm = LinearSVC()
svm.fit(X_train_tf, y_train)
svm_acc = accuracy_score(y_test, svm.predict(X_test_tf))

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_tf, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test_tf))

# ── 5. Results ────────────────────────────────────────
print("\n─── Model Accuracies ───")
print(f"Naive Bayes        : {nb_acc*100:.2f}%")
print(f"SVM (LinearSVC)    : {svm_acc*100:.2f}%")
print(f"Logistic Regression: {lr_acc*100:.2f}%")

print("\n─── Best Model (SVM) Report ───")
print(classification_report(y_test, svm.predict(X_test_tf), 
      target_names=["Ham", "Spam"]))

# ── 6. Test on Custom Emails ──────────────────────────
def predict(email):
    vec = tfidf.transform([email])
    pred = svm.predict(vec)[0]
    return "🚨 SPAM" if pred == 1 else "✅ HAM"

print("\n─── Custom Tests ───")
print(predict("Congratulations! You won a free iPhone. Click now!"))
print(predict("Hey, are we still meeting tomorrow at 5?"))
print(predict("WINNER!! Claim your $1000 prize now, call 9876543210"))
print(predict("Can you send me the notes from today's lecture?"))