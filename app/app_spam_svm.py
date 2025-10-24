import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords

# Load saved artifacts
with open("spam_svm_model.pkl","rb") as f:
    model = pickle.load(f)
with open("tfidf_vectorizer.pkl","rb") as f:
    vectorizer = pickle.load(f)

# Preprocessing
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

# Streamlit User Interface
st.set_page_config(page_title="Spam Classifier", page_icon="📧")
st.title("📩 SVM Spam Email Classifier (NLP)")

message = st.text_area("Enter your email / SMS text:")

if st.button("Predict"):
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned]).toarray()
    result = model.predict(vec)[0]
    if result == 1:
        st.error("🔔 This looks like **SPAM!**")
    else:
        st.success("✅ This is NOT spam.")

# Custom Footer
hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)
st.markdown("<center style='color:gray'>📧 Made by <b>Shivam</b> with ❤️ using SVM + Streamlit</center>", unsafe_allow_html=True)
