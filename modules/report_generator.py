import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from modules.data_engine import generate_data_profile

def generate_html_report(df: pd.DataFrame, dataset_name: str) -> str:
    """Generates styled HTML Executive Summary Report."""
    profile = generate_data_profile(df)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Top Metrics HTML
    top_metrics_html = f"""
    <div style="display: flex; gap: 15px; margin-bottom: 25px; flex-wrap: wrap;">
        <div style="background: #1e293b; padding: 18px 24px; border-radius: 10px; flex: 1; min-width: 160px; border: 1px solid #334155;">
            <div style="color: #94a3b8; font-size: 13px; font-weight: 600; text-transform: uppercase;">Total Rows</div>
            <div style="color: #38bdf8; font-size: 28px; font-weight: 700; margin-top: 5px;">{profile['total_rows']:,}</div>
        </div>
        <div style="background: #1e293b; padding: 18px 24px; border-radius: 10px; flex: 1; min-width: 160px; border: 1px solid #334155;">
            <div style="color: #94a3b8; font-size: 13px; font-weight: 600; text-transform: uppercase;">Total Columns</div>
            <div style="color: #818cf8; font-size: 28px; font-weight: 700; margin-top: 5px;">{profile['total_cols']}</div>
        </div>
        <div style="background: #1e293b; padding: 18px 24px; border-radius: 10px; flex: 1; min-width: 160px; border: 1px solid #334155;">
            <div style="color: #94a3b8; font-size: 13px; font-weight: 600; text-transform: uppercase;">Missing Cells</div>
            <div style="color: #f43f5e; font-size: 28px; font-weight: 700; margin-top: 5px;">{profile['missing_cells']:,} ({profile['missing_pct']}%)</div>
        </div>
        <div style="background: #1e293b; padding: 18px 24px; border-radius: 10px; flex: 1; min-width: 160px; border: 1px solid #334155;">
            <div style="color: #94a3b8; font-size: 13px; font-weight: 600; text-transform: uppercase;">Duplicate Rows</div>
            <div style="color: #fbbf24; font-size: 28px; font-weight: 700; margin-top: 5px;">{profile['duplicate_rows']}</div>
        </div>
    </div>
    """

    # Feature Summary Rows
    summary_rows = ""
    for idx, row in profile["summary_df"].iterrows():
        summary_rows += f"""
        <tr style="border-bottom: 1px solid #334155;">
            <td style="padding: 10px 14px; font-weight: 600; color: #f8fafc;">{row['Column']}</td>
            <td style="padding: 10px 14px; color: #cbd5e1;"><span style="background: #334155; padding: 3px 8px; border-radius: 4px; font-size: 12px;">{row['Type']}</span></td>
            <td style="padding: 10px 14px; color: #cbd5e1;">{row['Missing Count']} ({row['Missing %']}%)</td>
            <td style="padding: 10px 14px; color: #cbd5e1;">{row['Unique Values']}</td>
            <td style="padding: 10px 14px; color: #38bdf8;">{row['Mean'] if row['Mean'] is not None else '-'}</td>
            <td style="padding: 10px 14px; color: #38bdf8;">{row['Std Dev'] if row['Std Dev'] is not None else '-'}</td>
            <td style="padding: 10px 14px; color: #38bdf8;">{row['Min'] if row['Min'] is not None else '-'}</td>
            <td style="padding: 10px 14px; color: #38bdf8;">{row['Max'] if row['Max'] is not None else '-'}</td>
        </tr>
        """

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>DataPulse AI Executive Summary Report - {dataset_name}</title>
        <meta charset="utf-8">
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                background-color: #0f172a;
                color: #f8fafc;
                margin: 0;
                padding: 40px;
            }}
            .container {{
                max-width: 1100px;
                margin: 0 auto;
                background: #1e293b;
                padding: 40px;
                border-radius: 16px;
                box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.5);
                border: 1px solid #334155;
            }}
            .header {{
                border-bottom: 2px solid #334155;
                padding-bottom: 20px;
                margin-bottom: 30px;
            }}
            .header h1 {{
                margin: 0;
                font-size: 32px;
                color: #38bdf8;
                font-weight: 800;
                letter-spacing: -0.5px;
            }}
            .header p {{
                margin: 8px 0 0 0;
                color: #94a3b8;
                font-size: 14px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
                font-size: 14px;
            }}
            th {{
                background-color: #0f172a;
                color: #94a3b8;
                text-align: left;
                padding: 12px 14px;
                font-size: 12px;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }}
            .footer {{
                margin-top: 40px;
                padding-top: 20px;
                border-top: 1px solid #334155;
                text-align: center;
                color: #64748b;
                font-size: 12px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>⚡ DataPulse AI Executive Intelligence Report</h1>
                <p>Dataset Name: <strong>{dataset_name}</strong> | Generated At: {now_str}</p>
            </div>

            <h2>📌 Dataset Health & Volume Metrics</h2>
            {top_metrics_html}

            <h2>📊 Feature Profiling Summary Table</h2>
            <table>
                <thead>
                    <tr>
                        <th>Column</th>
                        <th>Type</th>
                        <th>Missing</th>
                        <th>Unique</th>
                        <th>Mean</th>
                        <th>Std Dev</th>
                        <th>Min</th>
                        <th>Max</th>
                    </tr>
                </thead>
                <tbody>
                    {summary_rows}
                </tbody>
            </table>

            <div class="footer">
                Generated automatically by DataPulse AI Intelligence Platform &copy; 2026. All rights reserved.
            </div>
        </div>
    </body>
    </html>
    """
    return html_content

def render_report_generator(df: pd.DataFrame, dataset_name: str):
    """Renders the Executive Report Generator view."""
    st.markdown("## 📄 Executive Report Generator")
    st.markdown("Generate and export a polished HTML executive summary report for stakeholders.")

    st.markdown("---")
    
    html_report = generate_html_report(df, dataset_name)

    col_btn1, col_btn2 = st.columns([1, 3])
    with col_btn1:
        st.download_button(
            label="📥 Download HTML Report",
            data=html_report,
            file_name=f"DataPulse_Executive_Report_{dataset_name.replace(' ', '_')}.html",
            mime="text/html",
            type="primary",
            use_container_width=True
        )

    st.markdown("### 👁️ Executive Summary Preview")
    st.components.v1.html(html_report, height=650, scrolling=True)
