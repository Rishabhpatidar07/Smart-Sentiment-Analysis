
import pandas as pd
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from preprocessing import preprocess_text

# Load dataset
data = pd.read_csv("dataset/sentiment_data.csv")

# Preprocess text
data["cleaned_text"] = data["text"].apply(preprocess_text)

# Input and output
X = data["cleaned_text"]
y = data["sentiment"]

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X_tfidf = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Successful!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model and vectorizer
os.makedirs("model", exist_ok=True)

with open("model/sentiment_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("model/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("Model and Vectorizer Saved Successfully!")
