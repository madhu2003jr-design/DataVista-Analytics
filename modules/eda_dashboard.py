import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from modules.data_engine import generate_data_profile, detect_outliers_iqr

def render_eda_dashboard(df: pd.DataFrame):
    """Renders the Automated Exploratory Data Analysis (EDA) dashboard."""
    st.markdown("## 🔬 Automated Exploratory Data Analysis (EDA)")
    st.markdown("Automated statistical summary, correlation analysis, outlier detection, and feature distribution maps.")

    if df is None or len(df) == 0:
        st.warning("No dataset loaded to profile. Please upload data in the Data Workspace.")
        return

    profile = generate_data_profile(df)

    # Top Metric KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Rows", f"{profile['total_rows']:,}")
    with col2:
        st.metric("Total Columns", f"{profile['total_cols']}")
    with col3:
        st.metric("Missing Cells", f"{profile['missing_cells']:,} ({profile['missing_pct']}%)")
    with col4:
        st.metric("Duplicate Rows", f"{profile['duplicate_rows']}")
    with col5:
        st.metric("Numeric Features", f"{len(profile['numeric_cols'])}")

    st.markdown("---")

    # Data Summary Table
    with st.expander("📊 Detailed Feature Profiling & Summary Table", expanded=True):
        st.dataframe(profile["summary_df"], use_container_width=True)

    st.markdown("### 🧬 Correlation & Feature Relationships")
    num_cols = profile["numeric_cols"]

    if len(num_cols) >= 2:
        tab_corr, tab_dist, tab_box, tab_outlier = st.tabs([
            "🔥 Correlation Heatmap", 
            "📈 Feature Distributions", 
            "📦 Category Box Plots", 
            "⚠️ Outlier Analysis (IQR)"
        ])

        with tab_corr:
            corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
            corr_matrix = df[num_cols].corr(method=corr_method).round(2)
            
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title=f"{corr_method.capitalize()} Correlation Heatmap",
                labels=dict(color="Correlation")
            )
            fig_corr.update_layout(height=480, template="plotly_white")
            st.plotly_chart(fig_corr, use_container_width=True)

        with tab_dist:
            selected_num = st.selectbox("Select Numeric Feature for Distribution Analysis", num_cols, index=0)
            nbins = st.slider("Number of Bins", 10, 100, 30)
            
            fig_dist = px.histogram(
                df, 
                x=selected_num, 
                nbins=nbins,
                marginal="box",
                title=f"Distribution of {selected_num}",
                color_discrete_sequence=["#2563EB"],
            )
            fig_dist.update_layout(height=450, template="plotly_white")
            st.plotly_chart(fig_dist, use_container_width=True)

        with tab_box:
            cat_cols = profile["categorical_cols"]
            if cat_cols:
                col_x, col_y = st.columns(2)
                with col_x:
                    selected_cat = st.selectbox("Category Feature (X-Axis)", cat_cols, index=0)
                with col_y:
                    selected_val = st.selectbox("Numeric Value (Y-Axis)", num_cols, index=0)
                
                fig_box = px.box(
                    df, 
                    x=selected_cat, 
                    y=selected_val, 
                    color=selected_cat,
                    title=f"{selected_val} Distribution by {selected_cat}",
                    template="plotly_white"
                )
                fig_box.update_layout(height=450)
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("No categorical features found in dataset for category box plot.")

        with tab_outlier:
            selected_outlier_col = st.selectbox("Select Column to Inspect Outliers", num_cols, index=0)
            outliers_df = detect_outliers_iqr(df, selected_outlier_col)
            
            col_o1, col_o2 = st.columns([1, 2])
            with col_o1:
                st.metric("Detected Outliers", f"{len(outliers_df):,}")
                st.caption(f"Rows where {selected_outlier_col} is outside 1.5x IQR boundary.")
            with col_o2:
                if not outliers_df.empty:
                    st.dataframe(outliers_df.head(50), use_container_width=True)
                else:
                    st.success("No statistical outliers detected in this feature!")

    else:
        st.warning("At least 2 numeric columns are required for correlation & pairwise visual analysis.")
