import streamlit as st
import pandas as pd
import plotly.express as px

def render_chart_builder(df: pd.DataFrame):
    """Renders the Interactive Visual Chart Builder Studio."""
    st.markdown("## 🎨 Visual Chart Studio & Custom Dashboard")
    st.markdown("Build custom dynamic visual charts with interactive bindings, aggregations, color groupings, and styling.")

    all_cols = df.columns.tolist()
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    col_controls, col_display = st.columns([1, 2.5])

    with col_controls:
        st.markdown("### ⚙️ Chart Configuration")
        chart_type = st.selectbox(
            "Select Chart Type",
            [
                "Bar Chart",
                "Line Chart",
                "Scatter Plot",
                "Histogram",
                "Box Plot",
                "Pie / Donut Chart",
                "Treemap",
                "Density Heatmap"
            ]
        )

        x_col = st.selectbox("X-Axis Feature", all_cols, index=0)
        y_col = st.selectbox("Y-Axis Feature (Optional)", ["None"] + num_cols, index=1 if num_cols else 0)

        color_col = st.selectbox("Color / Group By (Optional)", ["None"] + all_cols, index=0)
        
        agg_func = "Sum"
        if y_col != "None" and chart_type in ["Bar Chart", "Line Chart", "Pie / Donut Chart"]:
            agg_func = st.selectbox("Aggregation Function", ["Sum", "Mean", "Count", "Min", "Max", "Median"])

        color_scale = st.selectbox(
            "Color Palette", 
            ["Viridis", "Plasma", "Plotly3", "Turbo", "RdBu", "Set2", "Pastel"]
        )

    with col_display:
        st.markdown(f"### 📊 Rendered Chart: {chart_type}")
        
        try:
            # Data aggregation logic if applicable
            processed_df = df.copy()
            y_val = None if y_col == "None" else y_col
            color_val = None if color_col == "None" else color_col

            if chart_type in ["Bar Chart", "Line Chart", "Pie / Donut Chart"] and y_val is not None:
                group_cols = [x_col]
                if color_val and color_val not in group_cols:
                    group_cols.append(color_val)
                
                agg_dict = {
                    "Sum": "sum",
                    "Mean": "mean",
                    "Count": "count",
                    "Min": "min",
                    "Max": "max",
                    "Median": "median"
                }
                processed_df = processed_df.groupby(group_cols, as_index=False)[y_val].agg(agg_dict[agg_func])

            # Chart Generation
            fig = None
            if chart_type == "Bar Chart":
                fig = px.bar(
                    processed_df, 
                    x=x_col, 
                    y=y_val, 
                    color=color_val,
                    barmode="group",
                    color_continuous_scale=color_scale if color_val in num_cols else None,
                    template="plotly_dark",
                    title=f"{y_val or 'Count'} by {x_col}"
                )
            elif chart_type == "Line Chart":
                fig = px.line(
                    processed_df, 
                    x=x_col, 
                    y=y_val, 
                    color=color_val,
                    markers=True,
                    template="plotly_dark",
                    title=f"{y_val} over {x_col}"
                )
            elif chart_type == "Scatter Plot":
                size_col = st.selectbox("Bubble Size Feature (Optional)", ["None"] + num_cols, index=0)
                size_val = None if size_col == "None" else size_col
                
                fig = px.scatter(
                    processed_df, 
                    x=x_col, 
                    y=y_val, 
                    color=color_val,
                    size=size_val,
                    trendline="ols" if y_val and x_col in num_cols else None,
                    template="plotly_dark",
                    title=f"Scatter Plot: {y_val} vs {x_col}"
                )
            elif chart_type == "Histogram":
                fig = px.histogram(
                    df, 
                    x=x_col, 
                    color=color_val, 
                    marginal="box",
                    template="plotly_dark",
                    title=f"Histogram Distribution of {x_col}"
                )
            elif chart_type == "Box Plot":
                fig = px.box(
                    df, 
                    x=x_col, 
                    y=y_val, 
                    color=color_val,
                    template="plotly_dark",
                    title=f"Box Plot of {y_val or x_col}"
                )
            elif chart_type == "Pie / Donut Chart":
                fig = px.pie(
                    processed_df, 
                    names=x_col, 
                    values=y_val, 
                    color=color_val,
                    hole=0.4,
                    template="plotly_dark",
                    title=f"Distribution of {y_val or 'Count'} across {x_col}"
                )
            elif chart_type == "Treemap":
                path_cols = [x_col]
                if color_val and color_val not in path_cols:
                    path_cols.append(color_val)
                fig = px.treemap(
                    processed_df, 
                    path=path_cols, 
                    values=y_val,
                    template="plotly_dark",
                    title=f"Treemap Hierarchy ({x_col})"
                )
            elif chart_type == "Density Heatmap":
                fig = px.density_heatmap(
                    df, 
                    x=x_col, 
                    y=y_val, 
                    template="plotly_dark",
                    title=f"Density Heatmap: {y_val} vs {x_col}"
                )

            if fig:
                fig.update_layout(height=520, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error rendering chart: {str(e)}")

    st.markdown("---")
    with st.expander("📋 View Chart Data Table"):
        st.dataframe(df, use_container_width=True)
