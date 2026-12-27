# Employee Sentiment Analysis & Flight Risk Assessment

## Overview
This project implements an end-to-end NLP and analytics pipeline to evaluate employee sentiment from internal communications, identify flight risks, rank employees by engagement/sentiment, and model monthly sentiment trends using Linear Regression.

## Setup
1. Clone or extract this repository.
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` if you want to customize `DATA_PATH` or add an API key.

## Usage
1. **Generate sample dataset** (or place your SharePoint dataset at `data/employee_messages.csv`):
   ```bash
   python generate_data.py
   ```
2. **Run the full analysis pipeline**:
   ```bash
   python sentiment_analysis.py
   ```
3. View generated charts and summary CSVs in the `outputs/` directory.

## Methodology
1. **Sentiment Labeling:** Classifies each message as `Positive`, `Negative`, or `Neutral` using a domain-tuned lexicon/rule-based scorer (easily extensible to an LLM/transformer).
2. **EDA & Visualizations:** Generates distribution plots for sentiment counts, department breakdowns, and monthly trends.
3. **Monthly Sentiment Scoring:** Maps `Positive` (+1), `Neutral` (0), and `Negative` (-1) to compute monthly average sentiment scores per employee and organization-wide.
4. **Employee Ranking:** Ranks employees by overall average sentiment score and total positive/negative message counts.
5. **Flight Risk Identification:** Flags employees with `>= 4` negative messages within any rolling 30-day window or an overall negative sentiment average.
6. **Linear Regression Trend Model:** Fits a `scikit-learn` `LinearRegression` model on monthly sentiment scores to quantify the overall sentiment trajectory ($R^2$, slope, and forecast).
