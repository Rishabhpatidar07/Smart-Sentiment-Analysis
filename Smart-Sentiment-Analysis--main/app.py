
import streamlit as st
import pickle
import pandas as pd

from preprocessing import preprocess_text

# Load trained model
with open("model/sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Smart Sentiment Analysis",
    page_icon="😊",
    layout="wide"
)

# Initialize history
if "history" not in st.session_state:
    st.session_state.history = []

# Heading
st.title("😊 Smart Sentiment Analysis System")

st.markdown(
    "### NLP Based Text Sentiment Classification"
)

st.write(
    "Analyze any sentence and identify its sentiment "
    "using Machine Learning."
)

st.divider()

# Sidebar
st.sidebar.title("About Project")
st.sidebar.info(
    "This project uses NLP, TF-IDF and Naive Bayes "
    "to classify text into Positive, Negative and Neutral."
)

st.sidebar.subheader("Technologies")
st.sidebar.write("Python")
st.sidebar.write("NLTK")
st.sidebar.write("Scikit-learn")
st.sidebar.write("Streamlit")

# Main layout
left, right = st.columns([2, 1])

with left:

    st.subheader("Enter Your Text")

    user_text = st.text_area(
        "Write your sentence:",
        placeholder="Example: I love this product!",
        height=120
    )

    if st.button("Analyze Sentiment", type="primary"):

        if user_text.strip():

            cleaned_text = preprocess_text(user_text)

            input_vector = vectorizer.transform(
                [cleaned_text]
            )

            prediction = model.predict(input_vector)[0]

            probabilities = model.predict_proba(
                input_vector
            )[0]

            confidence = max(probabilities) * 100

            st.session_state.history.append({
                "Text": user_text,
                "Sentiment": prediction.title(),
                "Confidence": round(confidence, 2)
            })

            st.success("Analysis Completed!")

            if prediction == "positive":
                st.success("😊 Positive Sentiment")

            elif prediction == "negative":
                st.error("😞 Negative Sentiment")

            else:
                st.info("😐 Neutral Sentiment")

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.write("Processed Text:", cleaned_text)

        else:
            st.warning("Please enter some text.")

with right:

    st.subheader("Project Information")

    st.metric(
        "Total Predictions",
        len(st.session_state.history)
    )

    if st.session_state.history:

        latest = st.session_state.history[-1]

        st.write("Latest Prediction:")
        st.write(latest["Sentiment"])

st.divider()

# Dashboard
st.header("📊 Sentiment Dashboard")

if st.session_state.history:

    df = pd.DataFrame(st.session_state.history)

    sentiment_counts = (
        df["Sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        )
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("😊 Positive", int(sentiment_counts["Positive"]))
    col2.metric("😞 Negative", int(sentiment_counts["Negative"]))
    col3.metric("😐 Neutral", int(sentiment_counts["Neutral"]))

    st.subheader("Sentiment Distribution")

    st.bar_chart(sentiment_counts)

    st.subheader("Prediction History")

    st.dataframe(df, use_container_width=True)

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction History",
        data=csv_data,
        file_name="sentiment_history.csv",
        mime="text/csv"
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:

    st.info(
        "No predictions available. "
        "Enter some text to start analysis."
    )

st.divider()

st.caption(
    "Smart Sentiment Analysis System | "
    "Developed using Python, NLP and Machine Learning"
)
