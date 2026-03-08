# Fleek AI Supplier–Customer Matchmaker · Iteration 4.5 — Market-Aware + Conversion-Intelligence Suite
# Author: Danyal Karim

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import cv2
from PIL import Image
from datetime import datetime
import os

# ---------------- Page Setup ----------------
st.set_page_config(page_title="Fleek AI Intelligence Suite", layout="wide")
st.title("🧠 Fleek AI Supplier–Customer Matchmaker")
st.markdown("### Iteration 4.5 — Market-Aware + Conversion-Intelligence Suite")
st.caption("Dynamic threshold matchmaking • market visibility • AI inspection • educational insights")

# ---------------- Constants ----------------
BUYER_DATA = "data/buyer_orders.csv"
TREND_DATA = "data/category_trends.csv"
UPLOAD_PATH = "uploads/"

# ---------------- Helper Functions ----------------
@st.cache_data
def load_csv(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

def filter_matches(df, brand, category, grade):
    brand, category, grade = brand.lower(), category.lower(), grade.lower()
    mask = (
        df["brand"].str.lower().str.contains(brand, na=False)
        & df["L3"].str.lower().str.contains(category, na=False)
        & df["grade"].str.lower().str.contains(grade, na=False)
    )
    return df[mask]

def compute_avg_order_time(matches):
    matches["order_date"] = pd.to_datetime(matches["order_date"], errors="coerce")
    valid = matches["order_date"].dropna()
    if valid.empty:
        return np.nan
    avg_days = (datetime.now() - valid).dt.days.mean()
    return round(avg_days, 1)

def compute_quality_score(price, avg_price, grade, avg_order_time, style_type, quantity):
    weights = {
        "menswear": {"price":0.3,"grade":0.3,"recency":0.3,"volume":0.1},
        "womenswear":{"price":0.25,"grade":0.35,"recency":0.3,"volume":0.1},
        "rework":{"price":0.2,"grade":0.2,"recency":0.5,"volume":0.1},
        "vintage inspired":{"price":0.35,"grade":0.4,"recency":0.2,"volume":0.05},
    }.get(style_type.lower(),{"price":0.3,"grade":0.3,"recency":0.3,"volume":0.1})
    price_fit = 1 - abs(price - avg_price) / avg_price if avg_price else 0.7
    grade_fit = {"a":1,"b":0.8,"c":0.6}.get(grade.lower(),0.7)
    recency_fit = 1 - min((avg_order_time or 30)/60,1)
    volume_fit = 1 - min(quantity/500,1)
    score = (
        price_fit*weights["price"]+
        grade_fit*weights["grade"]+
        recency_fit*weights["recency"]+
        volume_fit*weights["volume"]
    )*100
    return round(score,1)

def compute_market_conversion_index(df, matches, category, qs):
    matched_gmv = (matches["price"]*matches["quantity"]).sum()
    cat_df = df[df["L3"].str.lower()==category.lower()]
    category_gmv = (cat_df["price"]*cat_df["quantity"]).sum()
    matched_cust = matches["buyer_id"].nunique()
    total_cust = cat_df["buyer_id"].nunique()
    if category_gmv==0 or total_cust==0: return 0.0
    raw = (matched_gmv/category_gmv)*(matched_cust/total_cust)*100
    return round(raw*(qs/100),2)

def compute_intelligence_index(qs, media_ok, mci):
    media_factor = 80 if media_ok else 60
    return round((qs*0.4 + media_factor*0.3 + mci*0.3),1)

def ai_visual_inspector(image: Image.Image, grade: str):
    img = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    brightness = np.mean(gray)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    if brightness>60 and blur>80:
        return True, f"✅ Image Approved — grade **{grade.upper()}** appears consistent."
    return False, "⚠️ Needs Revision — low lighting or clarity may misrepresent material quality."

def recommend_categories(trends_df, current_category):
    df = trends_df.sort_values("growth_rate", ascending=False)
    recs = df[df["category"].str.lower()!=current_category.lower()].head(2)
    return recs

# ---------------- Sidebar Inputs ----------------
st.sidebar.header("📦 Listing Details")
brand = st.sidebar.text_input("Brand (e.g., Nike)")
category = st.sidebar.text_input("L3 Category (e.g., Cargo Pants)")
style_type = st.sidebar.selectbox("Market Segment",["Menswear","Womenswear","Rework","Vintage Inspired"])
grade = st.sidebar.selectbox("Grade",["A","B","C"])
price = st.sidebar.number_input("Price (USD)",min_value=0.0,step=0.5)
quantity = st.sidebar.number_input("Quantity Available",min_value=1,step=1)
uploaded_image = st.sidebar.file_uploader("📸 Upload Listing Image (Required)",type=["png","jpg","jpeg"])

# ---------------- Data Loading ----------------
if not os.path.exists(BUYER_DATA):
    st.error("⚠️ Missing buyer dataset in /data folder.")
    st.stop()
buyer_df = load_csv(BUYER_DATA)
trend_df = load_csv(TREND_DATA) if os.path.exists(TREND_DATA) else pd.DataFrame({
    "category":["reworked hoodies","vintage jackets","cargo shorts","graphic tees"],
    "demand_score":[92,85,73,87],
    "growth_rate":[45,28,32,41],
})

if not brand.strip() or not category.strip() or price<=0:
    st.info("⬅️ Enter brand, category, price and upload an image to generate insights.")
    st.stop()
if not uploaded_image:
    st.warning("📸 Please upload at least one image for AI inspection.")
    st.stop()

# ---------------- Core Computation ----------------
matches = filter_matches(buyer_df, brand, category, grade)
if matches.empty:
    st.warning("No matching buyers found for this listing.")
    st.stop()

# --- Market Pool (Active Buyers last 60 days) ---
LOOKBACK_DAYS = 60
buyer_df["order_date"] = pd.to_datetime(buyer_df["order_date"], errors="coerce")
cutoff = datetime.now() - pd.DateOffset(days=LOOKBACK_DAYS)
recent_orders = buyer_df[buyer_df["order_date"] >= cutoff]
market_pool = recent_orders[
    (recent_orders["brand"].str.lower().str.contains(brand.lower())) &
    (recent_orders["L3"].str.lower().str.contains(category.lower()))
]
active_buyers = market_pool["buyer_id"].nunique()

# --- Conversion Time (avg days from listing to order) ---
matches["order_date"] = pd.to_datetime(matches["order_date"], errors="coerce")
if not matches.empty:
    first_order = matches["order_date"].min()
    last_order = matches["order_date"].max()
    conversion_time = round((last_order - first_order).days / max(matches["buyer_id"].nunique(),1),1)
else:
    conversion_time = np.nan

# --- Aggregate Averages ---
avg_price = matches["price"].mean()
avg_qty = matches["quantity"].mean()
avg_days = compute_avg_order_time(matches)
qs = compute_quality_score(price, avg_price, grade, avg_days, style_type, quantity)
mci = compute_market_conversion_index(buyer_df, matches, category, qs)

image_obj = Image.open(uploaded_image)
media_ok, media_message = ai_visual_inspector(image_obj, grade)
lii = compute_intelligence_index(qs, media_ok, mci)

# --- Dynamic Threshold (Adaptive to Market Demand) ---
avg_demand = trend_df["demand_score"].mean() if not trend_df.empty else 80
if avg_demand>85: MATCH_THRESHOLD = 85
elif avg_demand<70: MATCH_THRESHOLD = 75
else: MATCH_THRESHOLD = 80

# ---------------- Intelligence Display ----------------
st.subheader("📊 Listing Intelligence Overview")
cols = st.columns(6)
cols[0].metric("🧍 Active Buyers (60 days)", active_buyers)
cols[1].metric("💲 Avg Buyer Price", f"${avg_price:.2f}")
cols[2].metric("📦 Avg Qty Ordered", f"{avg_qty:.1f}")
cols[3].metric("⏳ Avg Order Time", f"{avg_days:.1f} days" if not np.isnan(avg_days) else "N/A")
cols[4].metric("⏱️ Conversion Time", f"{conversion_time:.1f} days" if not np.isnan(conversion_time) else "N/A")
cols[5].metric("⭐ Listing Quality Score", f"{qs}")

st.markdown(f"**Market Conversion Index (MCI):** `{mci:.1f}` — alignment with active buyer behavior.")
st.markdown(f"**Listing Intelligence Index (LII):** `{lii}/100` — overall readiness and market fit.")

# ---------------- Listing Intelligence Interpretation ----------------
if lii < 40:
    st.error("🔴 Weak Listing — major improvements needed in pricing, visuals, or quality.")
elif lii < 60:
    st.warning("🟡 Average Listing — improve clarity, refine price range, and strengthen buyer targeting.")
else:
    st.success("🟢 Strong Listing — LII ≥ 60 indicates a market-ready listing with strong conversion potential.")

st.caption("""
**Educational Insight:**  
- *Listing Intelligence Index (LII)* is a composite of Quality, Media and Market metrics.  
- A score **≥ 60** means your listing is strong and likely to attract buyers.  
- Focus on improving visuals and pricing balance to raise this score further.
""")

# --- Educational Insight Block ---
st.caption("""
**Educational Insight:**  
- *Active Buyers* → Unique buyers in last 60 days for this brand × category.  
- *Conversion Time* → Avg days for similar listings to convert to orders.  
- *Quality Score* → Price fairness, grade, recency, stock balance.  
- *Market Conversion Index* → Buyer alignment strength.  
- *LII ≥ threshold* → Eligible for AI Matchmaker.  
""")

# ---------------- AI Visual Inspector ----------------
st.markdown("### 🖼️ AI Visual Inspector — Prototype Assessment")
st.image(image_obj, caption="Uploaded Listing Image", width=350)
st.info(media_message)

# ---------------- Conditional AI Matchmaker ----------------
if qs >= MATCH_THRESHOLD:
    st.markdown("### 💘 Fleek AI Matchmaker — Buyer Compatibility Scan")
    matches["match_strength"] = matches.apply(
        lambda r: max(0, (1 - abs(r["price"] - price) / (r["price"] + 1))) * 70
        + (100 if r["grade"].lower() == grade.lower() else 80) * 0.15
        + np.clip(100 - compute_avg_order_time(pd.DataFrame([r])) * 2, 0, 100) * 0.15,
        axis=1,
    )
    matches["match_strength"] = matches["match_strength"].clip(0,100)
    top = matches.sort_values("match_strength",ascending=False).head(5)
    avg_strength = top["match_strength"].mean()

    st.success("✅ High-potential buyers found based on pricing, quality, and activity.")
    st.markdown(f"**Average Compatibility:** {avg_strength:.1f}%")

    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("buyer_name",sort="-y",title="Buyer"),
            y=alt.Y("match_strength",title="Compatibility (%)"),
            color=alt.Color("match_strength",scale=alt.Scale(scheme="teals")),
            tooltip=["buyer_name","brand","L3","price","quantity","match_strength"],
        )
        .properties(width=600,height=300)
    )
    st.altair_chart(chart,use_container_width=True)

    st.dataframe(
        top[["buyer_name","brand","L3","grade","price","quantity","order_date","match_strength"]],
        use_container_width=True
    )
else:
    st.info(f"🧠 Listing Quality below {MATCH_THRESHOLD} — optimize pricing or visuals to unlock AI Matchmaker.")

# ---------------- Sourcing Advisor ----------------
st.markdown("### 🧭 Sourcing Advisor — Where to Look Next")
recs = recommend_categories(trend_df, category)
for _, r in recs.iterrows():
    st.markdown(f"- **{r['category'].title()}** — Demand Score {r['demand_score']}, Growth ↑ {r['growth_rate']} %")
st.caption("Focus on high-growth categories to expand sourcing opportunities.")

# ---------------- Footer ----------------
st.markdown("---")
st.caption("Iteration 4.5 — Market-Aware + Conversion-Intelligence Suite with AI Visual Inspector and Dynamic Threshold.")
