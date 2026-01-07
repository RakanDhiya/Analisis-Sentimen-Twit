import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("sentiment_analysis_results.csv")

sentiment_counts = data["Sentiment"].value_counts()

plt.figure(figsize=(10, 6))
sentiment_counts.plot(kind="bar", color=["green", "red", "blue"])
plt.title("Distribusi Hasil Analisis Sentimen")
plt.xlabel("Kategori Sentimen")
plt.ylabel("Jumlah")
plt.xticks(rotation=45)
plt.grid(axis="y")

plt.tight_layout()
plt.show()
