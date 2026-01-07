import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("sentiment_analysis_results.csv")


def classify_sentiment(score):
    if score > 0:
        return "Positif"
    elif score < 0:
        return "Negatif"
    else:
        return "Netral"


df["Kategori Sentimen"] = df["Sentiment"].apply(classify_sentiment)

sentiment_counts = df["Kategori Sentimen"].value_counts()

plt.figure(figsize=(8, 6))
plt.pie(
    sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%", startangle=90
)
plt.title("Distribusi Hasil Analisis Sentimen")
plt.axis("equal")  
plt.show()
