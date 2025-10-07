import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

def compute_match_scores(buyer_orders: pd.DataFrame, category: str, price: float):
    df = buyer_orders.copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # filter buyers in same category (L3)
    matched = df[df["L3"].str.lower() == category.lower()]
    if matched.empty:
        matched = df.copy()

    avg_price = matched["price"].mean()
    avg_qty = matched["quantity"].mean()
    avg_days = (datetime.now() - matched["order_date"]).dt.days.mean()

    # normalize differences
    scaler = MinMaxScaler()
    matched["norm_price"] = scaler.fit_transform(matched[["price"]])

    price_similarity = max(0, 1 - abs(price - avg_price) / avg_price)
    grade_map = {"A": 1.0, "B": 0.8, "C": 0.6}
    grade_score = matched["grade"].map(grade_map).mean()

    similarity_score = min(max((0.5*price_similarity + 0.5*grade_score), 0), 1)
    conversion_potential = min(max(similarity_score * np.random.uniform(0.8, 1.0), 0), 1)

    summary = {
        "avg_price": round(avg_price,2),
        "avg_quantity": round(avg_qty,2),
        "avg_days": round(avg_days,1)
    }
    return similarity_score*100, conversion_potential*100, summary
