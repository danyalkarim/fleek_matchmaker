def generate_feedback(scores):
    tips=[]
    if scores["media_score"]<60: tips.append("Improve photo lighting or sharpness.")
    if scores["market_score"]<65: tips.append("Category growth is moderate — highlight uniqueness.")
    if scores["LII"]>90: tips.append("Excellent listing — maintain consistency.")
    if not tips: tips.append("Listing quality is balanced across metrics.")
    return " ".join(tips)
