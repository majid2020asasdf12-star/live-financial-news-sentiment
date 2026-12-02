# Live Financial News Sentiment Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/majid2020asasdf12-star/live-financial-news-sentiment/blob/main/live_financial_news.ipynb)

A Python project that collects English-language business news from BBC Business RSS and classifies headline sentiment with a pretrained FinBERT model.

## Features

- Live RSS news collection without an API key
- Positive, neutral and negative sentiment classification with confidence scores
- Duplicate detection, CSV export and sentiment charts
- Optional five-minute refresh loop in Google Colab

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `live_financial_news.ipynb`.
3. Select **Runtime > Run all**.
4. To enable periodic updates, set `AUTO_REFRESH = True` in the final code cell. Stop the cell to end updates.

## Run locally

```bash
pip install -r requirements.txt
python live_financial_news.py
```

The standalone Python script performs a single update. The generated CSV is saved locally and excluded from version control.

## Limitations

The model analyzes headlines rather than full articles. Confidence is not measured accuracy. Automatic updates require an active Colab runtime. The project does not provide investment advice. News content remains subject to the original publisher's terms; the dataset is not redistributed here.

## Sources

- [BBC Business RSS](https://feeds.bbci.co.uk/news/business/rss.xml)
- [FinBERT model](https://huggingface.co/ProsusAI/finbert)
- [FinBERT paper](https://arxiv.org/abs/1908.10063)

## Author

Majed Alotaibi — Financial Technology Student, Umm Al-Qura University
