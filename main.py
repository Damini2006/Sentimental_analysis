import streamlit as st 
import joblib 

# Load fixed vectorizer and model
vec = joblib.load("vector.pkl")           # TfidfVectorizer
ml = joblib.load("model_saved.pkl")       # RandomForestClassifier

# Sentiment map
sentiment = {1: "Positive Feedback 😊", 0: "Neutral Feedback 😐", -1: "Negative Feedback 😑"}

st.title("📝 Comment Analyzer")

st.slider("Rate Us", 0, 7, 1)
cmnt = st.text_area("Enter Your Comments")

if st.button("Analyze Sentiment"):
    v = vec.transform([cmnt])          # ✅ Now this will not throw error
    prd = ml.predict(v)[0]
    st.write(f"Predicted Sentiment: {sentiment.get(prd, 'Unknown')}")
