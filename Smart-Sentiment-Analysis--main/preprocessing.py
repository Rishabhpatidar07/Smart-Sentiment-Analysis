
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
nltk.download("stopwords", quiet=True)

# Initialize tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


def preprocess_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Split text into words
    words = text.split()

    # Remove stopwords and apply stemming
    cleaned_words = []

    for word in words:
        if word not in stop_words:
            cleaned_words.append(stemmer.stem(word))

    return " ".join(cleaned_words)


# Testing
if __name__ == "__main__":

    sample_text = "I am loving this amazing product!"

    result = preprocess_text(sample_text)

    print("Original Text:", sample_text)
    print("Processed Text:", result)
