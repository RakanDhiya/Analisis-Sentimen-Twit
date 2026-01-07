import tweepy
from textblob import TextBlob
import pandas as pd

BEARER_TOKEN = ""
client = tweepy.Client(bearer_token=BEARER_TOKEN)

def get_tweets(query, max_results=100):
    tweets = client.search_recent_tweets(query=query, max_results=max_results)
    return tweets.data if tweets.data else []

def analyze_sentiment(tweets):
    tweet_data = []
    for tweet in tweets:
        analysis = TextBlob(tweet.text)
        tweet_data.append({
            'Tweet': tweet.text,
            'Sentiment': analysis.sentiment.polarity
        })
    return pd.DataFrame(tweet_data)

if __name__ == "__main__":
    query = "Tech Winter"
    tweets = get_tweets(query, max_results=100)
    
    if tweets:
        sentiment_df = analyze_sentiment(tweets)

        print(sentiment_df)

        sentiment_df.to_csv('sentiment_analysis_results.csv', index=False)
    else:
        print("Tidak ada tweet yang ditemukan untuk query:", query)
