import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)
model = joblib.load("models/best_svm_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
st.title("SMS Spam Detection")
st.write("Enter a message to check if it is Spam or Ham.")

user_message = st.text_area("Enter your message:")
if st.button("Predict"):
    if user_message.strip() == "":
        st.warning("Please enter a message.")
    else:
        cleaned_message = clean_text(user_message)
        message_tfidf = tfidf.transform([cleaned_message])
        prediction = model.predict(message_tfidf)[0]

        if prediction == "spam":
            st.error("This message is SPAM!")
        else:
            st.success("This message is HAM (Normal).")