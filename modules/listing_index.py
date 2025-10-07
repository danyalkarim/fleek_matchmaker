import pandas as pd

def compute_indices(similarity_score, conversion_potential, media_metrics, category, trends_df):
    mdf = pd.DataFrame(media_metrics)
    media_score = mdf[["sharpness","brightness","contrast"]].mean().mean()

    match = trends_df[trends_df["category"].str.lower()==category.lower()]
    if not match.empty:
        demand, growth = match.iloc[0]["demand_score"], match.iloc[0]["growth_rate"]
        market_score = 0.6*demand + 0.4*growth
    else:
        market_score = 60

    LII = (0.35*similarity_score + 0.25*media_score + 0.25*conversion_potential + 0.15*market_score)
    return {
        "media_score": round(media_score,2),
        "market_score": round(market_score,2),
        "LII": round(LII,2)
    }
