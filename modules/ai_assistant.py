import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

def process_nl_query(df: pd.DataFrame, query: str) -> dict:
    """Interprets natural language query on the dataset and returns analytical insights + chart."""
    q = query.lower().strip()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime64", "datetime"]).columns.tolist()

    mentioned_cats = [c for c in cat_cols if c.lower() in q]
    mentioned_nums = [c for c in num_cols if c.lower() in q]
    mentioned_dates = [c for c in date_cols if c.lower() in q]

    summary_text = ""
    table_df = pd.DataFrame()
    fig = None

    if any(w in q for w in ["top", "best", "highest", "most", "maximum"]):
        group_col = mentioned_cats[0] if mentioned_cats else (cat_cols[0] if cat_cols else None)
        target_num = mentioned_nums[0] if mentioned_nums else (num_cols[0] if num_cols else None)
        
        if group_col and target_num:
            top_df = df.groupby(group_col)[target_num].sum().reset_index()
            top_df = top_df.sort_values(target_num, ascending=False).head(5)
            table_df = top_df
            top_name = top_df.iloc[0][group_col]
            top_val = top_df.iloc[0][target_num]
            
            summary_text = (
                f"🏆 **Top Performer**: The highest performing **{group_col}** is **'{top_name}'** "
                f"with total **{target_num}** of **{top_val:,.2f}**, accounting for "
                f"**{(top_val / df[target_num].sum() * 100):.1f}%** of total overall volume."
            )
            fig = px.bar(top_df, x=group_col, y=target_num, color=group_col, title=f"Top 5 {group_col} by {target_num}", template="plotly_white")

    elif any(w in q for w in ["average", "avg", "mean", "benchmark"]):
        group_col = mentioned_cats[0] if mentioned_cats else (cat_cols[0] if cat_cols else None)
        target_num = mentioned_nums[0] if mentioned_nums else (num_cols[0] if num_cols else None)
        
        if group_col and target_num:
            avg_df = df.groupby(group_col)[target_num].mean().reset_index()
            table_df = avg_df.sort_values(target_num, ascending=False)
            overall_avg = df[target_num].mean()
            
            summary_text = (
                f"📊 **Benchmark Analysis**: Overall mean **{target_num}** is **{overall_avg:,.2f}**. "
                f"Category **'{table_df.iloc[0][group_col]}'** leads with an average of **{table_df.iloc[0][target_num]:,.2f}**."
            )
            fig = px.bar(avg_df, x=group_col, y=target_num, color=group_col, title=f"Average {target_num} by {group_col}", template="plotly_white")

    elif any(w in q for w in ["trend", "time", "date", "over time", "monthly"]):
        date_col = mentioned_dates[0] if mentioned_dates else (date_cols[0] if date_cols else None)
        target_num = mentioned_nums[0] if mentioned_nums else (num_cols[0] if num_cols else None)
        
        if date_col and target_num:
            df_time = df.sort_values(date_col)
            table_df = df_time[[date_col, target_num]].head(100)
            
            summary_text = (
                f"📈 **Temporal Dynamics**: Analyzed **{target_num}** over time ({date_col}). "
                f"Recorded values range from **{df[target_num].min():,.2f}** to **{df[target_num].max():,.2f}**."
            )
            fig = px.line(df_time, x=date_col, y=target_num, title=f"{target_num} Timeline Trend", template="plotly_white")

    if not summary_text:
        target_num = num_cols[0] if num_cols else None
        target_cat = cat_cols[0] if cat_cols else None
        if target_num and target_cat:
            table_df = df.groupby(target_cat)[target_num].sum().reset_index().head(10)
            summary_text = (
                f"⚡ **Analytical Insight**: Evaluated breakdown of **{target_num}** across **{target_cat}**. "
                f"Total sum across active dataset is **{df[target_num].sum():,.2f}**."
            )
            fig = px.bar(table_df, x=target_cat, y=target_num, title=f"{target_num} by {target_cat}", template="plotly_white")
        else:
            summary_text = "Evaluated dataset parameters. Enter specific column names or metrics for deep targeted analytics."

    return {
        "query": query,
        "summary": summary_text,
        "table": table_df,
        "figure": fig
    }

def render_ai_assistant(df: pd.DataFrame):
    """Renders the AI Data Assistant conversational interface."""
    st.markdown("## 🤖 AI Data Assistant")
    st.markdown("Ask questions in natural language to inspect metrics, find top performers, and build charts instantly.")

    if df is None or len(df) == 0:
        st.warning("Please load a dataset to interact with the AI Data Assistant.")
        return

    # Sample Suggested Prompt Buttons
    st.markdown("#### 💡 Quick Analytical Suggestions")
    s1, s2, s3 = st.columns(3)
    
    prompt_input = ""
    with s1:
        if st.button("🏆 Show Top Categories by Revenue"): prompt_input = "Show top categories by revenue"
    with s2:
        if st.button("📊 Average Values Benchmark"): prompt_input = "What is the average metric values?"
    with s3:
        if st.button("📈 Trend Over Time"): prompt_input = "Show trend over time"

    user_query = st.text_input("💬 Ask a Question About Your Dataset:", value=prompt_input, placeholder="e.g. Which category has the highest sales?")

    if user_query:
        with st.spinner("Analyzing dataset metrics and generating visualization..."):
            res = process_nl_query(df, user_query)
            
            st.markdown(res["summary"])
            
            if res["figure"]:
                st.plotly_chart(res["figure"], use_container_width=True)
                
            if not res["table"].empty:
                with st.expander("📋 View Data Summary Table"):
                    st.dataframe(res["table"], use_container_width=True)
