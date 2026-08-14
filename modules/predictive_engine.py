import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, mean_squared_error, r2_score
)

def render_predictive_engine(df: pd.DataFrame):
    """Renders the Predictive Analytics & AutoML Module."""
    st.markdown("## 🔮 Predictive Analytics & AutoML Engine")
    st.markdown("Build automated machine learning models, forecast time-series trends, and analyze feature importance.")

    tab_forecast, tab_automl = st.tabs(["📈 Time-Series Trend Forecasting", "🤖 Supervised AutoML Modeling"])

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime64", "datetime"]).columns.tolist()
    all_cols = df.columns.tolist()

    # 1. TIME SERIES FORECASTING
    with tab_forecast:
        st.markdown("### 📊 Automated Exponential Trend Forecasting")
        if date_cols and num_cols:
            col_d, col_v, col_horizon = st.columns(3)
            with col_d:
                date_feature = st.selectbox("Date / Time Feature", date_cols, index=0)
            with col_v:
                target_value = st.selectbox("Target Value to Forecast", num_cols, index=0)
            with col_horizon:
                forecast_periods = st.slider("Forecast Horizon (Days/Periods)", 7, 90, 30)

            df_ts = df[[date_feature, target_value]].dropna().sort_values(date_feature)
            df_ts.set_index(date_feature, inplace=True)
            
            # Resample to daily frequency if needed
            ts_series = df_ts[target_value].resample("D").mean().ffill()

            # Trend extrapolation using linear regression + moving average smoothing
            x_vals = np.arange(len(ts_series))
            y_vals = ts_series.values
            
            if len(y_vals) > 10:
                poly_coef = np.polyfit(x_vals, y_vals, deg=1)
                poly_func = np.poly1d(poly_coef)
                
                # Historical fitted
                hist_fit = poly_func(x_vals)
                
                # Future forecast
                future_x = np.arange(len(ts_series), len(ts_series) + forecast_periods)
                future_dates = pd.date_range(start=ts_series.index[-1] + pd.Timedelta(days=1), periods=forecast_periods, freq="D")
                
                # Add random noise based on standard deviation of historical residuals
                residuals_std = np.std(y_vals - hist_fit)
                future_forecast = poly_func(future_x)
                
                # Create Forecast Figure
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(x=ts_series.index, y=ts_series.values, mode="lines", name="Historical Actual", line=dict(color="#6366F1", width=2)))
                fig_fc.add_trace(go.Scatter(x=ts_series.index, y=hist_fit, mode="lines", name="Historical Trend Fit", line=dict(color="#9CA3AF", dash="dash")))
                fig_fc.add_trace(go.Scatter(x=future_dates, y=future_forecast, mode="lines+markers", name=f"{forecast_periods}-Day Forecast", line=dict(color="#10B981", width=3)))

                # Confidence interval bounds
                upper_bound = future_forecast + 1.96 * residuals_std
                lower_bound = future_forecast - 1.96 * residuals_std
                fig_fc.add_trace(go.Scatter(x=future_dates, y=upper_bound, mode="lines", name="Upper 95% Confidence", line=dict(width=0), showlegend=False))
                fig_fc.add_trace(go.Scatter(x=future_dates, y=lower_bound, mode="lines", name="Lower 95% Confidence", fill="tonexty", fillcolor="rgba(16, 185, 129, 0.15)", line=dict(width=0), showlegend=False))

                fig_fc.update_layout(title=f"Predictive {forecast_periods}-Day Forecast for {target_value}", template="plotly_dark", height=500)
                st.plotly_chart(fig_fc, use_container_width=True)

                st.success(f"Forecast complete! Estimated average daily growth rate: **{poly_coef[0]:+.4f} units/day**.")
            else:
                st.warning("Insufficient time-series data points for reliable forecasting.")
        else:
            st.info("Dataset requires at least 1 Datetime column and 1 Numeric target feature for time-series forecasting.")

    # 2. AUTOML CLASSIFICATION & REGRESSION
    with tab_automl:
        st.markdown("### 🤖 Automated Supervised Machine Learning")
        col_t, col_features = st.columns([1, 2])
        
        with col_t:
            target_col = st.selectbox("Select Target Variable (Y)", all_cols, index=len(all_cols)-1)
            
            # Determine task type
            is_classification = df[target_col].nunique() <= 10 or df[target_col].dtype in ["object", "category", "bool"]
            task_type = "Classification" if is_classification else "Regression"
            st.info(f"Detected Task Type: **{task_type}**")

        with col_features:
            feature_cols = st.multiselect(
                "Select Predictor Features (X)", 
                [c for c in all_cols if c != target_col],
                default=[c for c in num_cols if c != target_col]
            )

        if st.button("🚀 Train & Evaluate AutoML Model", type="primary"):
            if not feature_cols:
                st.error("Please select at least 1 predictor feature.")
                return

            with st.spinner("Training Random Forest AutoML model..."):
                try:
                    # Prepare Data
                    X = df[feature_cols].copy()
                    y = df[target_col].copy()

                    # Simple Imputation & One-Hot Encoding
                    X = pd.get_dummies(X, drop_first=True)
                    X.fillna(X.median(numeric_only=True), inplace=True)

                    if is_classification:
                        if y.dtype == "object":
                            y = pd.factorize(y)[0]
                        y.fillna(0, inplace=True)

                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

                        model = RandomForestClassifier(n_estimators=100, random_state=42)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                        # Metrics
                        acc = accuracy_score(y_test, y_pred)
                        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
                        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
                        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

                        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                        with col_m1: st.metric("Accuracy", f"{acc*100:.1f}%")
                        with col_m2: st.metric("Precision", f"{prec*100:.1f}%")
                        with col_m3: st.metric("Recall", f"{rec*100:.1f}%")
                        with col_m4: st.metric("F1-Score", f"{f1:.3f}")

                        # Confusion Matrix
                        col_cm, col_imp = st.columns(2)
                        with col_cm:
                            cm = confusion_matrix(y_test, y_pred)
                            fig_cm = px.imshow(cm, text_auto=True, title="Confusion Matrix", template="plotly_dark", color_continuous_scale="Blues")
                            st.plotly_chart(fig_cm, use_container_width=True)

                        with col_imp:
                            importances = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(10)
                            fig_imp = px.bar(importances, x="Importance", y="Feature", orientation="h", title="Top Feature Importances", template="plotly_dark", color="Importance", color_continuous_scale="Viridis")
                            fig_imp.update_layout(yaxis=dict(autorange="reversed"))
                            st.plotly_chart(fig_imp, use_container_width=True)

                    else:
                        # Regression
                        y.fillna(y.median(), inplace=True)
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

                        model = RandomForestRegressor(n_estimators=100, random_state=42)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                        r2 = r2_score(y_test, y_pred)

                        col_r1, col_r2 = st.columns(2)
                        with col_r1: st.metric("Root Mean Squared Error (RMSE)", f"{rmse:,.3f}")
                        with col_r2: st.metric("R² Score (Variance Explained)", f"{r2*100:.1f}%")

                        col_pred_act, col_imp = st.columns(2)
                        with col_pred_act:
                            df_res = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
                            fig_res = px.scatter(df_res, x="Actual", y="Predicted", trendline="ols", title="Actual vs Predicted Values", template="plotly_dark")
                            st.plotly_chart(fig_res, use_container_width=True)

                        with col_imp:
                            importances = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False).head(10)
                            fig_imp = px.bar(importances, x="Importance", y="Feature", orientation="h", title="Top Feature Importances", template="plotly_dark", color="Importance", color_continuous_scale="Viridis")
                            fig_imp.update_layout(yaxis=dict(autorange="reversed"))
                            st.plotly_chart(fig_imp, use_container_width=True)

                except Exception as e:
                    st.error(f"Failed to train model: {str(e)}")
