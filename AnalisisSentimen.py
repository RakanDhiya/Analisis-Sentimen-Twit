"""
Ambil tweet terbaru untuk sebuah query, analisis sentimennya dengan
TextBlob, lalu simpan hasilnya ke CSV yang dipakai oleh
sentiment_dashboard.py.

Jalankan:
    python get_tweets.py
"""
import tweepy
from textblob import TextBlob
import pandas as pd

BEARER_TOKEN = ""
CSV_PATH = "sentiment_analysis_results.csv"

client = tweepy.Client(bearer_token=BEARER_TOKEN)


def get_tweets(query, max_results=100):
    tweets = client.search_recent_tweets(query=query, max_results=max_results)
    return tweets.data if tweets.data else []


def analyze_sentiment(tweets):
    tweet_data = []
    for tweet in tweets:
        analysis = TextBlob(tweet.text)
        tweet_data.append({
            "Tweet": tweet.text,
            "Sentiment": analysis.sentiment.polarity,
        })
    return pd.DataFrame(tweet_data)


if __name__ == "__main__":
    query = "Tech Winter"
    tweets = get_tweets(query, max_results=100)

    if tweets:
        sentiment_df = analyze_sentiment(tweets)
        print(sentiment_df)
        sentiment_df.to_csv(CSV_PATH, index=False)
        print(f"\nTersimpan {len(sentiment_df)} tweet ke {CSV_PATH}")
        print("Lanjutkan dengan: python sentiment_dashboard.py")
    else:
        print("Tidak ada tweet yang ditemukan untuk query:", query)
