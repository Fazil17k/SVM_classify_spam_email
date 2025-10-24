import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Load dataset
df = pd.read_csv("data/spam.csv", encoding="latin1")

# Clean text
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

df = df.rename(columns={'v1': 'label', 'v2': 'message'})

df['clean_message'] = df['message'].apply(clean_text)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Vectorize
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['clean_message']).toarray()
y = df['label_num']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# Evaluate
pred = svm_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))

# Save model & vectorizer
with open("spam_svm_model.pkl","wb") as f:
    pickle.dump(svm_model, f)

with open("tfidf_vectorizer.pkl","wb") as f:
    pickle.dump(tfidf, f)

print("Model & Vectorizer saved successfully!")
