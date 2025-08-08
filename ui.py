import streamlit as st
import joblib

# ✅ FIXED: Correct loading of vectorizer and model
vec = joblib.load("cmnts.pkl")       # This is your TfidfVectorizer
ml = joblib.load("vector.pkl")       # This is your RandomForestClassifier

# Sentiment label mapping
sentiment = {
    1: "🟢 Positive Feedback 😊",
    0: "🟡 Neutral Feedback 😐",
    -1: "🔴 Negative Feedback 😑"
}

# 🧾 Page Configuration
st.set_page_config(page_title="Comment Analyzer", page_icon="📝", layout="centered")

# 🖼️ Title
st.markdown("<h1 style='text-align: center; color: #4B4453;'>📝 Comment Analyzer</h1>", unsafe_allow_html=True)

# 📊 Rating Slider (for fun)
rating = st.slider("📊 Rate Us (for feedback purposes only)", 0, 7)

# 💬 Comment input
cmnt = st.text_area("💬 Enter Your Comment")

# 🔍 Prediction
if st.button("🔍 Analyze Sentiment"):
    if cmnt.strip() == "":
        st.warning("⚠️ Please enter a comment before analyzing.")
    else:
        # ✅ Vectorize and Predict
        v = vec.transform([cmnt])
        prd = ml.predict(v)[0]

        # 🧠 Display prediction result
        st.markdown(f"<h4 style='color: #888;'>Prediction Label: <code>{prd}</code></h4>", unsafe_allow_html=True)
        feedback = sentiment.get(prd, "❓ Unknown Sentiment")
        st.success(f"🎯 Sentiment Detected: {feedback}")
