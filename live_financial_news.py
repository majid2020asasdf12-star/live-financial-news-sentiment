"""Live financial news sentiment analysis.
Install: pip install transformers torch requests pandas matplotlib ipython
"""
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, clear_output
from transformers import pipeline
import torch

RSS_URL = "https://feeds.bbci.co.uk/news/business/rss.xml"
MODEL_NAME = "ProsusAI/finbert"
CSV_FILE = Path("financial_news_dataset.csv")
REFRESH_SECONDS = 300
LABELS = ["Positive", "Neutral", "Negative"]
COLUMNS = ["Headline", "Published", "Source", "URL", "Sentiment", "Confidence"]

# Load the pretrained model once (GPU if available).
classifier = pipeline(
    "text-classification", model=MODEL_NAME,
    device=0 if torch.cuda.is_available() else -1
)

def fetch_news():
    """Read real headlines from the BBC Business RSS feed."""
    response = requests.get(RSS_URL, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content)

    news = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        url = (item.findtext("link") or "").strip()
        if title and url:
            news.append({
                "Headline": title,
                "Published": item.findtext("pubDate") or "",
                "Source": "BBC Business",
                "URL": url
            })

    if not news:
        raise ValueError("No headlines received from the RSS feed.")

    return pd.DataFrame(news).drop_duplicates("URL").reset_index(drop=True)

def analyze_news(news):
    """Predict sentiment for every headline using FinBERT."""
    results = classifier(
        news["Headline"].tolist(), truncation=True, batch_size=8
    )
    analyzed = news.copy()
    analyzed["Sentiment"] = [r["label"].capitalize() for r in results]
    analyzed["Confidence"] = [round(r["score"] * 100, 2) for r in results]
    return analyzed[COLUMNS]


def update_dataset():
    """Fetch headlines and add new or edited titles to the CSV dataset."""
    news = fetch_news()
    old = (pd.read_csv(CSV_FILE) if CSV_FILE.exists()
           else pd.DataFrame(columns=COLUMNS))

    seen = set(zip(old["URL"], old["Headline"]))
    new = news.loc[[
        (url, title) not in seen
        for url, title in zip(news["URL"], news["Headline"])
    ]]

    if not new.empty:
        analyzed = analyze_news(new)
        dataset = pd.concat([old, analyzed], ignore_index=True) if not old.empty else analyzed
        dataset = dataset.drop_duplicates("URL", keep="last")
    else:
        dataset = old

    dataset = dataset[COLUMNS].reset_index(drop=True)
    dataset.to_csv(CSV_FILE, index=False, encoding="utf-8-sig")
    return dataset, len(new)

def show_results(dataset, new_count):
    """Display the collected dataset and sentiment distribution."""
    counts = dataset["Sentiment"].value_counts().reindex(LABELS, fill_value=0)
    print("Last successful update (UTC):", pd.Timestamp.now(tz="UTC"))
    print("Total unique articles:", len(dataset))
    print("New or edited headlines:", new_count)
    summary = pd.DataFrame({
        "Count": counts,
        "Percentage": (counts / len(dataset) * 100).round(2)
    })
    display(summary)
    display(dataset.tail(20).iloc[::-1].reset_index(drop=True))

    ax = counts.plot.bar(color=["#24865b", "#8a929e", "#cf4a4a"], rot=0)
    ax.set_title("Financial News Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of articles")
    plt.tight_layout()
    plt.show()
    plt.close()

if __name__ == "__main__":
    dataset, new_count = update_dataset()
    show_results(dataset, new_count)
