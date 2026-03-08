# 🧠 Fleek AI Supplier–Customer Matchmaker · Iteration 4.9 — Teal Edition
# Author: Danyal Karim
# Features: Roman Urdu Guidance • Analyse Button • Dynamic Insights • Underrated Category Advisor

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import cv2
from PIL import Image
from datetime import datetime
import os

# ---------------- 🌈 Page Setup ----------------
st.set_page_config(page_title="Fleek AI Intelligence Suite", layout="wide")
FLEEK_TEAL = "#009999"
st.markdown(f"<h1 style='color:{FLEEK_TEAL};'>🧠 Fleek AI Supplier–Customer Matchmaker</h1>", unsafe_allow_html=True)
st.markdown("### Iteration 4.9 — Market-Aware + Roman Urdu Advisor Flow (Teal Edition)")
st.caption("Check → Learn → Improve → Unlock Matchmaker → Grow Your Customer Base")

# ---------------- 📂 Constants ----------------
BUYER_DATA = "data/buyer_orders.csv"
TREND_DATA = "data/category_trends.csv"
UPLOAD_PATH = "uploads/"

# ---------------- 🧩 Helper Functions ----------------
@st.cache_data
def load_csv(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.strip()
    return df

def filter_matches(df, brand, category, grade):
    mask = (
        df["brand"].str.lower().str.contains(brand.lower(), na=False)
        & df["L3"].str.lower().str.contains(category.lower(), na=False)
        & df["grade"].str.lower().str.contains(grade.lower(), na=False)
    )
    return df[mask].copy()

def compute_avg_order_time(matches):
    if "order_date" not in matches.columns:
        return np.nan
    matches.loc[:, "order_date"] = pd.to_datetime(matches["order_date"], errors="coerce")
    valid = matches["order_date"].dropna()
    if valid.empty:
        return np.nan
    return round((datetime.now() - valid).apply(lambda x: x.days).mean(), 1)

# 🧮 Listing Quality Score (LQS)
def compute_quality_score(price, avg_price, grade, avg_order_time, style_type, quantity):
    weights = {
        "menswear": {"price":0.25,"grade":0.25,"recency":0.35,"volume":0.15},
        "womenswear":{"price":0.25,"grade":0.3,"recency":0.35,"volume":0.1},
        "rework":{"price":0.2,"grade":0.2,"recency":0.45,"volume":0.15},
        "vintage inspired":{"price":0.3,"grade":0.4,"recency":0.25,"volume":0.05},
    }.get(style_type.lower(),{"price":0.3,"grade":0.3,"recency":0.3,"volume":0.1})

    # --- component fits ---
    price_fit = 1 - abs(price - avg_price) / avg_price if avg_price else 0.7
    price_fit = max(price_fit, 0)  # prevent negative
    grade_fit = {"a":1,"b":0.8,"c":0.6}.get(grade.lower(),0.7)
    recency_fit = 1 - min((avg_order_time or 30)/60,1)
    volume_fit = 1 - min(quantity/500,1)

    score = (
        price_fit*weights["price"]
        + grade_fit*weights["grade"]
        + recency_fit*weights["recency"]
        + volume_fit*weights["volume"]
    )*100
    return round(max(score,0),1)

# 📈 Market Win Rate (MWR)
def compute_market_win_rate(df, matches, category):
    matched_gmv = (matches["price"]*matches["quantity"]).sum()
    cat_df = df[df["L3"].str.lower()==category.lower()]
    category_gmv = (cat_df["price"]*cat_df["quantity"]).sum()
    matched_cust = matches["buyer_id"].nunique()
    total_cust = cat_df["buyer_id"].nunique()
    if category_gmv==0 or total_cust==0: return 0.0
    value_share = matched_gmv / category_gmv
    reach_share = matched_cust / total_cust
    return round((value_share*0.6 + reach_share*0.4)*100,2)

# 🧠 Listing Intelligence Index (LII)
def compute_lii(lqs, media_ok, mwr):
    media_factor = 80 if media_ok else 60
    raw = (lqs*0.4 + media_factor*0.3 + mwr*0.3)
    if lqs < 70:  # can't be excellent if poor listing quality
        raw *= 0.85
    return round(max(raw,0),1)

# 📸 AI Visual Inspector
def ai_visual_inspector(image: Image.Image, grade: str):
    img = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    brightness = np.mean(gray)
    blur = cv2.Laplacian(gray, cv2.CV_64F).var()
    if brightness>60 and blur>80:
        return True, "✅ Tasveer sahi roshni aur focus mein hai — buyers ko product samajh aayega."
    return False, "⚠️ Tasveer dull ya blur lag rahi hai — behtar roshni aur plain background ka istemal karein."

# 🔍 Sourcing Advisor — Underrated categories
def recommend_categories():
    data = [
        {"category":"linen shirts","demand_score":78,"growth_rate":16,"vendor_presence":"Medium"},
        {"category":"pleated skirts","demand_score":82,"growth_rate":14,"vendor_presence":"Medium"},
        {"category":"canvas jackets","demand_score":75,"growth_rate":18,"vendor_presence":"Low"},
    ]
    return pd.DataFrame(data)

# ---------------- 🧾 Sidebar Inputs ----------------
st.sidebar.header("📦 Listing Tafseelat")
brand = st.sidebar.text_input("Brand (misal: Nike)")
category = st.sidebar.text_input("L3 Category (misal: Cargo Pants)")
style_type = st.sidebar.selectbox("Market Segment",["Menswear","Womenswear","Rework","Vintage Inspired"])
grade = st.sidebar.selectbox("Grade",["A","B","C"])
price = st.sidebar.number_input("Price (USD)",min_value=0.0,step=0.5)
quantity = st.sidebar.number_input("Quantity",min_value=1,step=1)
uploaded_image = st.sidebar.file_uploader("📸 Listing ki Tasveer (Zaroori)",type=["png","jpg","jpeg"])

# ---------------- 📊 Load Data ----------------
if not os.path.exists(BUYER_DATA):
    st.error("⚠️ buyer_orders.csv missing hai /data folder mein."); st.stop()
buyer_df = load_csv(BUYER_DATA)

if not brand.strip() or not category.strip() or price<=0 or not uploaded_image:
    st.info("⬅️ Brand, category, price aur tasveer daalein phir **Analyse Listing** dabayein.")
    st.stop()

# ---------------- ▶️ Analyse Button ----------------
if not st.button("🔍 Analyse Listing"):
    st.info("Jab ready hon, **Analyse Listing** dabayein taake AI aapki listing ka jaiza le.")
    st.stop()

# ---------------- 🧮 Computations ----------------
matches = filter_matches(buyer_df, brand, category, grade)
# --- Smart Advisor if no matches found ---
matches = filter_matches(buyer_df, brand, category, grade)

if matches.empty:
    st.warning("⚠️ Aapki current listing ka direct match buyers ke saath nahi mila.")
    
    # Step 1: Compare with broader category
    cat_df = buyer_df[buyer_df["L3"].str.lower() == category.lower()]
    if cat_df.empty:
        st.error("Iss category ka koi market data available nahi hai.")
        st.stop()

    # Step 2: Compute market averages
    avg_market_price = cat_df["price"].mean()
    top_grades = cat_df["grade"].value_counts().head(2).index.tolist()
    active_buyers = cat_df["buyer_id"].nunique()

    st.markdown(f"""
    ### 📊 Market Snapshot for {category.title()}
    - **Active Buyers (60 din):** {active_buyers}  
    - **Avg Market Price:** ${avg_market_price:.2f}  
    - **Popular Grades:** {", ".join(top_grades)}  
    """)

    # Step 3: Friendly vendor advice
    st.info(f"""
    🧠 *Fleek Advisor ke Mutabiq:*  
    - Aapki current listing `{brand.title()} ({grade.upper()})` buyers ki demand se thodi different hai.  
    - Buyers ne zyada tar grade **{top_grades[0]}** listings khareedi hain.  
    - Is category mein average price **${avg_market_price:.2f}** hai — apni price uske qareeb rakhein.  
    - Photo ki roshni aur clarity behtar karke aap market readiness improve kar sakte hain.  
    """)
    
    st.caption("Better grade + sahi price range + behtar visuals = Market Ready Listing.")
    st.stop()


LOOKBACK_DAYS = 60
buyer_df["order_date"] = pd.to_datetime(buyer_df["order_date"], errors="coerce")
cutoff = datetime.now() - pd.DateOffset(days=LOOKBACK_DAYS)
recent_orders = buyer_df[buyer_df["order_date"] >= cutoff]
market_pool = recent_orders[
    (recent_orders["brand"].str.lower().str.contains(brand.lower()))
    & (recent_orders["L3"].str.lower().str.contains(category.lower()))
]
active_buyers = market_pool["buyer_id"].nunique()

avg_price = matches["price"].mean()
avg_qty = matches["quantity"].mean()
avg_days = compute_avg_order_time(matches)
lqs = compute_quality_score(price, avg_price, grade, avg_days, style_type, quantity)
mwr = compute_market_win_rate(buyer_df, matches, category)
image_obj = Image.open(uploaded_image)
media_ok, media_message = ai_visual_inspector(image_obj, grade)
lii = compute_lii(lqs, media_ok, mwr)

# ---------------- 💲 Dynamic Price Feedback ----------------
price_diff = abs(price - avg_price) / avg_price if avg_price else 0

if price_diff > 0.25:
    st.warning(f"""
**💲 Price Insight:** Market average hai **${avg_price:.2f}**.
Aapki price {price_diff*100:.1f}% different hai — apni price ko thoda qareeb layein 
(±10–15% ke range mein) taake buyers zyada interested hon.
""")
elif 0.10 < price_diff <= 0.25:
    st.info(f"""
**💲 Price Check:** Market average **${avg_price:.2f}** ke aas paas rakhein.
Aapki price thodi upar hai — agar thoda kam karen to conversion chances badhenge.
""")
else:
    st.success(f"""
**💲 Price Fit:** Aapki price market average **${avg_price:.2f}** ke kareeb hai — bohat acha kaam!
""")

# ---------------- 💡 Vendor Guidance ----------------
st.markdown(f"<h4 style='color:{FLEEK_TEAL};'>💡 Vendor Guide — Apni Listing Behtar Banayein</h4>", unsafe_allow_html=True)


# ---------------- 📈 Intelligence Overview ----------------
st.markdown(f"<h3 style='color:{FLEEK_TEAL};'>📊 Listing Intelligence Overview</h3>", unsafe_allow_html=True)
cols = st.columns(5)
cols[0].metric("🧍 Active Buyers (60 din)", active_buyers)
cols[1].metric("💲 Avg Buyer Price", f"${avg_price:.2f}")
cols[2].metric("📦 Avg Qty Ordered", f"{avg_qty:.1f}")
cols[3].metric("⏳ Avg Order Time", f"{avg_days:.1f} din" if not np.isnan(avg_days) else "N/A")
cols[4].metric("⭐ Product Quality score (PQS)", f"{lqs}")

st.caption(f"Aakhri 60 din mein **{active_buyers} buyers** ne {brand.title()} ke similar {category.title()} purchase kiye hain.")
st.markdown(f"**MSP (Market Share Power):** `{mwr:.1f}%` — {category.title()} ki category mein aapke select kiye huye brand ka market share.")
st.markdown(f"**MRS (Market Readiness Score):** `{lii}/100` — aapki listing market ke hisaab se kitni tayyar hai — quality, photo aur demand ko mila ke se.")

# ---------------- 📘 Educational Awareness ----------------
st.markdown(f"<h4 style='color:{FLEEK_TEAL};'>📘 Apne Metrics Samjhein</h4>", unsafe_allow_html=True)
st.info(f"""
**PQS (Product Quality Score):** Price, grade aur timing ka balance market ke saath.  
**MSP (Market Share Power):** {category.title()} category mein aapke select kiye huye brand ka market share.  
**MRS (Market Readiness Score):** Listing quality, photo aur market demand ka combined tayyari score.  
""")


# ---------------- 💡 Vendor Guidance ----------------
st.markdown(f"<h4 style='color:{FLEEK_TEAL};'>💡 Vendor Guide — Apni Listing Behtar Banayein</h4>", unsafe_allow_html=True)
if lqs < 60:
    st.warning(f"""
**Listing abhi kamzor hai.**
- Market average price: **${avg_price:.2f}**, apni price ko thoda qareeb layein.
- Tasveer ko behtar roshni aur clear focus mein lein.
- Grade aur category ka dobara jaiza lein.
""")
elif 60 <= lqs < 80:
    st.info("""
**Listing theek hai lekin improvement mumkin hai.**
- Price market se 10–15 % ke andar rakhein.
- Product ki front aur back clear shot upload karein.
- Description mein fabric aur fitting ka zikr karein.
""")
else:
    st.success("""
**Shandar!**
- Listing market trend ke saath align kar rahi hai.
- Matchmaker unlock kar ke naye buyers tak pohchain.
""")

# ---------------- 🖼️ AI Visual Inspector ----------------
st.markdown(f"<h4 style='color:{FLEEK_TEAL};'>🖼️ AI Visual Inspector</h4>", unsafe_allow_html=True)
st.image(image_obj, caption="Aapki Listing Tasveer", width=350)
st.info(media_message)

# ---------------- 💘 AI Matchmaker ----------------
# ---------------- Matchmaker ----------------
st.markdown("---")
st.markdown("## 💘 AI Matchmaker — Kya Aapki Listing Ready Hai?")

MATCH_THRESHOLD = 80
if lqs >= MATCH_THRESHOLD:
    st.success(f"✅ LQS ≥ {MATCH_THRESHOLD} — AI Matchmaker unlock ho gaya!")

    # Calculate match strengths
    matches["match_strength"] = matches.apply(
        lambda r: max(0,(1-abs(r["price"]-price)/(r["price"]+1)))*70
        + (100 if r["grade"].lower()==grade.lower() else 80)*0.15
        + np.clip(100 - compute_avg_order_time(pd.DataFrame([r]))*2,0,100)*0.15,
        axis=1,
    ).clip(0,100)

    top = matches.sort_values("match_strength",ascending=False).head(5)
    avg_strength = top["match_strength"].mean()

    st.markdown(f"📣 Aakhri 60 din mein **{active_buyers} buyers** ne similar listings khareedein.")
    st.markdown(f"**Average Compatibility:** {avg_strength:.1f}%")

    # Chart without buyer names for privacy
    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("L3",sort="-y",title="Category"),
            y=alt.Y("match_strength",title="Compatibility (%)"),
            color=alt.Color("match_strength",scale=alt.Scale(scheme="teals")),
            tooltip=["brand","L3","price","quantity","match_strength"],
        ).properties(width=600,height=300)
    )
    st.altair_chart(chart,use_container_width=True)

    st.markdown("### 💬 Potential Buyer Leads")
    for _, r in top.iterrows():
        chat_url = f"https://fleek.market/chats/{r['buyer_id']}"
        st.markdown(f"🛒 {r['brand']} — {int(r['quantity'])} pcs @ ${r['price']:.2f} | 👉 [Chat Now]({chat_url})")

else:
    st.info(f"🔒 AI Matchmaker abhi band hai — apni Listing Quality Score {MATCH_THRESHOLD} se upar layein taake buyers se direct connect ho sakein.")


# ---------------- 🧭 Sourcing Advisor ----------------
st.markdown(f"<h4 style='color:{FLEEK_TEAL};'>🧭 Sourcing Advisor — Next Focus</h4>", unsafe_allow_html=True)
recs = recommend_categories()
for _, r in recs.iterrows():
    st.markdown(f"- **{r['category'].title()}** — Demand {r['demand_score']} | Growth ↑ {r['growth_rate']} % | Vendor Presence: {r['vendor_presence']}")
st.caption("Underrated lekin high-growth categories par focus karke naye buyers tak pohchein.")

# ---------------- ⚙️ Footer ----------------
st.markdown("---")
st.caption("Iteration 4.9 — Fleek Teal Edition with Analyse Button, Dynamic Feedback, and Market Advisor Flow.")
