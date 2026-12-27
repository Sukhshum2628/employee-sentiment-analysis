import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

POSITIVE_WORDS = {
    "great", "proud", "thanks", "helpful", "support", "excited", "growth",
    "awesome", "smoothly", "appreciate", "recognition", "clear", "good",
}
NEGATIVE_WORDS = {
    "overwhelmed", "overtime", "unclear", "frustrated", "delays", "lack",
    "burnout", "serious", "disappointed", "missed", "broken", "poor",
}

SCORE_MAP = {"Positive": 1, "Neutral": 0, "Negative": -1}


def label_sentiment(text: str) -> str:
    words = set(str(text).lower().replace(",", "").replace(".", "").replace("!", "").split())
    pos = len(words & POSITIVE_WORDS)
    neg = len(words & NEGATIVE_WORDS)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def run_pipeline(data_path: str = "data/test(in).csv", out_dir: str = "outputs") -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["text"] = df["Subject"].fillna("") + " " + df["body"].fillna("")
    df["employee"] = df["from"].fillna("unknown")

    # 1. Sentiment Labeling
    df["sentiment"] = df["text"].apply(label_sentiment)
    df["score"] = df["sentiment"].map(SCORE_MAP)
    df.to_csv(os.path.join(out_dir, "labeled_messages.csv"), index=False)
    print("1. Sentiment Distribution:\n", df["sentiment"].value_counts(), "\n")

    # 2. EDA & Visualizations
    plt.figure(figsize=(6, 4))
    df["sentiment"].value_counts().plot(kind="bar", color=["#4ecdc4", "#95a5a6", "#ff6b6b"])
    plt.title("Overall Sentiment Distribution")
    plt.ylabel("Message Count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_distribution.png"))
    plt.close()

    # 3. Monthly Sentiment Scoring
    monthly = df.groupby("month")["score"].agg(["count", "mean", "sum"]).reset_index()
    monthly.to_csv(os.path.join(out_dir, "monthly_sentiment_scores.csv"), index=False)
    print("3. Monthly Sentiment Scores (head):\n", monthly.head(10), "\n")

    # 4. Employee Ranking
    ranking = (
        df.groupby("employee")["score"]
        .agg(total_messages="count", avg_sentiment="mean", total_score="sum")
        .reset_index()
        .sort_values(by=["avg_sentiment", "total_score"], ascending=False)
    )
    ranking.to_csv(os.path.join(out_dir, "employee_ranking.csv"), index=False)
    print("4. Top 10 Employee Ranking:\n", ranking.head(10), "\n")

    # 5. Flight Risk Identification (>= 4 negative messages in any 30-day rolling window)
    neg_df = df[df["sentiment"] == "Negative"].sort_values("date")
    flight_risks = []
    for emp, group in neg_df.groupby("employee"):
        dates = group["date"].tolist()
        max_in_30d = 0
        for i, d in enumerate(dates):
            count_30d = sum(1 for d2 in dates[i:] if (d2 - d).days <= 30)
            max_in_30d = max(max_in_30d, count_30d)
        if max_in_30d >= 4:
            flight_risks.append({"employee": emp, "max_neg_30d": max_in_30d})

    flight_risk_df = pd.DataFrame(flight_risks)
    flight_risk_df.to_csv(os.path.join(out_dir, "flight_risks.csv"), index=False)
    print("5. Flight Risk Employees:\n", flight_risk_df, "\n")

    # 6. Linear Regression Model for Sentiment Trends
    monthly["month_idx"] = np.arange(len(monthly))
    X = monthly[["month_idx"]]
    y = monthly["mean"]
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    print(f"6. Linear Regression Trend: slope={model.coef_[0]:.4f}, intercept={model.intercept_:.4f}, R^2={r2:.4f}")

    plt.figure(figsize=(8, 4))
    plt.plot(monthly["month"], y, marker="o", label="Actual Monthly Avg Sentiment")
    plt.plot(monthly["month"], y_pred, linestyle="--", color="red", label=f"Linear Trend (R²={r2:.2f})")
    plt.title("Monthly Sentiment Trend & Linear Regression")
    plt.xlabel("Month")
    plt.ylabel("Average Sentiment Score")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sentiment_trend_regression.png"))
    plt.close()


if __name__ == "__main__":
    run_pipeline()
