# ==========================================
# SMS Spam Detection using NLP
# ==========================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from sklearn.preprocessing import LabelEncoder
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load Dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Display First 5 Rows
print(df.head())

# Dataset Information
df.info()

# Dataset Shape
print("Shape:", df.shape)

# Total Elements
print("Size:", df.size)

# Check Duplicate Records
print("Duplicate Rows:", df.duplicated().sum())

# ==========================================
# Data Cleaning
# ==========================================

# Remove Unnecessary Columns
df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], inplace=True)

# Rename Columns
df.rename(columns={"v1": "target", "v2": "text"}, inplace=True)

# Remove Duplicate Records
df = df.drop_duplicates().reset_index(drop=True)

# Encode Target Column
encoder = LabelEncoder()
df["target"] = encoder.fit_transform(df["target"])

print(df.head())

# ==========================================
# Exploratory Data Analysis (EDA)
# ==========================================

# Check Class Distribution
print(df["target"].value_counts())

# Count Plot
ax = sns.countplot(data=df, x="target")

for container in ax.containers:
    ax.bar_label(container)

plt.title("Ham vs Spam Messages")
plt.show()

# Pie Chart
plt.pie(
    df["target"].value_counts(),
    labels=["HAM", "SPAM"],
    autopct="%1.1f%%"
)

plt.title("Message Distribution")
plt.axis("equal")
plt.show()

# ==========================================
# Download NLTK Resources
# ==========================================

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ==========================================
# Feature Engineering
# ==========================================

# Number of Characters
df["num_char"] = df["text"].apply(len)

# Number of Words
df["num_words"] = df["text"].apply(lambda x: len(word_tokenize(x)))

# Number of Sentences
df["num_sent"] = df["text"].apply(lambda x: len(sent_tokenize(x)))

print(df.head())

# Statistical Summary
print(df[df["target"] == 1][["num_char", "num_words", "num_sent"]].describe())
print(df[df["target"] == 0][["num_char", "num_words", "num_sent"]].describe())

# ==========================================
# Data Visualization
# ==========================================

# Character Distribution
plt.figure(figsize=(12,6))
sns.histplot(df[df["target"] == 0]["num_char"], label="Ham")
sns.histplot(df[df["target"] == 1]["num_char"], color="red", label="Spam")
plt.legend()
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")
plt.show()

# Word Distribution
plt.figure(figsize=(12,6))
sns.histplot(df[df["target"] == 0]["num_words"], label="Ham")
sns.histplot(df[df["target"] == 1]["num_words"], color="red", label="Spam")
plt.legend()
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# Text Preprocessing
# ==========================================

# Initialize Stopwords and Lemmatizer
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Function for Text Preprocessing
def text_preprocess(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Tokenize text
    words = text.split()

    # Remove stopwords
    words = [word for word in words if word not in stop_words]

    # Perform lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]

    # Join words back into a sentence
    return " ".join(words)

# Apply preprocessing
df["text"] = df["text"].apply(text_preprocess)

print(df["text"].head())

# ==========================================
# Word Cloud Visualization
# ==========================================

wc = WordCloud(
    width=500,
    height=400,
    min_font_size=8,
    background_color="yellow"
)

# Spam Word Cloud
spam_wc = wc.generate(
    df[df["target"] == 1]["text"].str.cat(sep=" ")
)

plt.figure(figsize=(10, 8))
plt.imshow(spam_wc)
plt.axis("off")
plt.title("Spam Word Cloud")
plt.show()

# Ham Word Cloud
ham_wc = wc.generate(
    df[df["target"] == 0]["text"].str.cat(sep=" ")
)

plt.figure(figsize=(10, 8))
plt.imshow(ham_wc)
plt.axis("off")
plt.title("Ham Word Cloud")
plt.show()

# ==========================================
# Most Frequent Words in Spam Messages
# ==========================================

spam_corpus = []

for message in df[df["target"] == 1]["text"]:
    for word in message.split():
        spam_corpus.append(word)

top_spam_words = pd.DataFrame(
    Counter(spam_corpus).most_common(30)
)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_spam_words[0], y=top_spam_words[1])
plt.xticks(rotation=90)
plt.title("Top 30 Most Frequent Spam Words")
plt.show()

# ==========================================
# Most Frequent Words in Ham Messages
# ==========================================

ham_corpus = []

for message in df[df["target"] == 0]["text"]:
    for word in message.split():
        ham_corpus.append(word)

top_ham_words = pd.DataFrame(
    Counter(ham_corpus).most_common(30)
)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_ham_words[0], y=top_ham_words[1])
plt.xticks(rotation=90)
plt.title("Top 30 Most Frequent Ham Words")
plt.show()

# ==========================================
# TF-IDF Vectorization
# ==========================================

tfidf = TfidfVectorizer(max_features=3000)

X = tfidf.fit_transform(df["text"]).toarray()
y = df["target"]

print("Feature Matrix Shape:", X.shape)

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=2,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# Train Multinomial Naive Bayes Model
# ==========================================

model = MultinomialNB()
model.fit(X_train, y_train)

# ==========================================
# Make Predictions
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# Model Evaluation
# ==========================================

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

#=========================================================
#Classification Report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.show()