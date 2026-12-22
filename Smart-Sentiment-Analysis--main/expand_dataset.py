
import pandas as pd

items = [
    "product", "movie", "service", "food", "experience",
    "app", "phone", "book", "course", "website"
]

positive_words = [
    "amazing", "excellent", "wonderful", "fantastic", "awesome",
    "great", "beautiful", "perfect", "helpful", "enjoyable"
]

negative_words = [
    "terrible", "awful", "horrible", "poor", "disappointing",
    "bad", "useless", "boring", "annoying", "unpleasant"
]

neutral_words = [
    "average", "ordinary", "acceptable", "standard", "typical",
    "okay", "moderate", "normal", "usual", "reasonable"
]

templates = {
    "positive": [
        "I think this {item} is {word}",
        "This {item} looks {word}",
        "I find the {item} very {word}",
        "The {item} is really {word}",
        "Overall the {item} seems {word}",
        "I feel this {item} is {word}",
        "My experience with this {item} was {word}",
        "Everyone says this {item} is {word}",
        "I consider this {item} quite {word}",
        "This {item} makes me feel {word}"
    ],
    "negative": [
        "I think this {item} is {word}",
        "This {item} looks {word}",
        "I find the {item} very {word}",
        "The {item} is really {word}",
        "Overall the {item} seems {word}",
        "I feel this {item} is {word}",
        "My experience with this {item} was {word}",
        "Everyone says this {item} is {word}",
        "I consider this {item} quite {word}",
        "This {item} makes me feel {word}"
    ],
    "neutral": [
        "I think this {item} is {word}",
        "This {item} looks {word}",
        "I find the {item} fairly {word}",
        "The {item} is quite {word}",
        "Overall the {item} seems {word}",
        "I feel this {item} is {word}",
        "My experience with this {item} was {word}",
        "This {item} appears {word}",
        "I consider this {item} {word}",
        "This {item} is generally {word}"
    ]
}

data = []

for sentiment, words in [
    ("positive", positive_words),
    ("negative", negative_words),
    ("neutral", neutral_words)
]:
    for i, item in enumerate(items):
        for j, word in enumerate(words):
            template = templates[sentiment][(i + j) % 10]

            sentence = template.format(
                item=item,
                word=word
            )

            data.append({
                "text": sentence,
                "sentiment": sentiment
            })

df = pd.DataFrame(data)

df.to_csv("dataset/sentiment_data.csv", index=False)

print("Dataset created successfully!")
print("Total sentences:", len(df))
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())
