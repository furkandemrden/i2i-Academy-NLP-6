import pandas as pd
import re
from textblob import TextBlob

# Load the dataset
df = pd.read_csv(
    "dataset/yelp_labelled.txt",
    sep="\t",
    header=None,
    names=["Review", "Sentiment"]
)

# Common English stop words
stop_words = {
    "a", "an", "the", "is", "are", "was", "were",
    "am", "be", "been", "being",
    "and", "or", "but",
    "if", "then", "than",
    "of", "to", "in", "on", "at", "for", "with",
    "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below",
    "from", "up", "down", "out", "off", "over", "under",
    "again", "further", "once",
    "here", "there",
    "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such",
    "no", "nor",
    "only", "own", "same", "so", "too", "very",
    "can", "will", "just", "should", "now",
    "i", "me", "my", "myself",
    "we", "our", "ours",
    "you", "your", "yours",
    "he", "him", "his",
    "she", "her", "hers",
    "it", "its",
    "they", "them", "their"
}


# Function to clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


# Function to predict sentiment
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"


# Clean reviews
df["Cleaned_Review"] = df["Review"].apply(clean_text)

# Predict sentiment
df["Predicted_Sentiment"] = df["Cleaned_Review"].apply(get_sentiment)

# Convert predictions to numeric values
df["Predicted_Label"] = df["Predicted_Sentiment"].map({
    "Positive": 1,
    "Negative": 0,
    "Neutral": -1
})

# Calculate accuracy (ignoring neutral predictions)
comparison = df[df["Predicted_Label"] != -1]

accuracy = (
    comparison["Predicted_Label"] == comparison["Sentiment"]
).mean() * 100

# -------------------------------
# OUTPUTS
# -------------------------------

print("=" * 70)
print("FIRST 10 REVIEWS")
print("=" * 70)

print(df[["Review", "Cleaned_Review", "Predicted_Sentiment"]].head(10))

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print(df.info())

print("\n" + "=" * 70)
print("TOTAL REVIEWS")
print("=" * 70)

print(len(df))

print("\n" + "=" * 70)
print("SENTIMENT STATISTICS")
print("=" * 70)

print(df["Predicted_Sentiment"].value_counts())

print("\n" + "=" * 70)
print("MODEL ACCURACY")
print("=" * 70)

print(f"Accuracy: {accuracy:.2f}%")