import streamlit as st, plotly.express as px, pandas as pd

def show_media_metrics(media_metrics):
    df = pd.DataFrame(media_metrics)
    st.subheader("📸 Media Quality Overview")
    st.dataframe(df.style.background_gradient(cmap="RdYlGn"), use_container_width=True)
    fig = px.scatter_3d(df, x="brightness", y="contrast", z="sharpness",
                        color="sharpness", title="Media Attribute Distribution")
    st.plotly_chart(fig, use_container_width=True)
