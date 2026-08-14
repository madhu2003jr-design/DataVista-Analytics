import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple

def auto_clean_types(df: pd.DataFrame) -> pd.DataFrame:
    """Intelligently parses dates and numeric fields (removing $, %, commas)."""
    cleaned = df.copy()
    
    for col in cleaned.columns:
        # Check if object column contains dates or numeric formatted as string
        if cleaned[col].dtype == "object":
            sample = cleaned[col].dropna().astype(str).head(50)
            
            # Try date conversion if column name suggests date or sample looks like date
            if any(k in col.lower() for k in ["date", "time", "year", "month", "day", "timestamp"]):
                try:
                    cleaned[col] = pd.to_datetime(cleaned[col])
                    continue
                except Exception:
                    pass

            # Try numeric conversion after stripping currency/percent symbols
            cleaned_str = cleaned[col].astype(str).str.replace("$", "", regex=False)\
                                                  .str.replace(",", "", regex=False)\
                                                  .str.replace("%", "", regex=False).str.strip()
            
            try:
                converted = pd.to_numeric(cleaned_str, errors="coerce")
                # If majority of non-null values convert to numeric, apply conversion
                if converted.notna().sum() > 0.6 * len(cleaned[col].dropna()):
                    cleaned[col] = converted
            except Exception:
                pass

    return cleaned

def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Parses uploaded file (CSV, Excel, Parquet, JSON) into pandas DataFrame."""
    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(uploaded_file)
    elif filename.endswith(".parquet"):
        df = pd.read_parquet(uploaded_file)
    elif filename.endswith(".json"):
        df = pd.read_json(uploaded_file)
    else:
        raise ValueError("Unsupported file format. Upload CSV, Excel, Parquet, or JSON.")

    return auto_clean_types(df)

def generate_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes comprehensive statistical profile of the dataset."""
    total_rows, total_cols = df.shape
    total_cells = total_rows * total_cols
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells) * 100, 2) if total_cells > 0 else 0
    duplicate_rows = int(df.duplicated().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64", "datetime"]).columns.tolist()

    # Column level statistics
    column_stats = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        null_count = int(df[col].isna().sum())
        null_pct = round((null_count / total_rows) * 100, 2) if total_rows > 0 else 0
        unique_count = int(df[col].nunique())

        stat_entry = {
            "Column": col,
            "Type": dtype,
            "Missing Count": null_count,
            "Missing %": null_pct,
            "Unique Values": unique_count,
            "Mean": None,
            "Std Dev": None,
            "Min": None,
            "Median": None,
            "Max": None,
            "Skewness": None,
        }

        if col in numeric_cols and not df[col].dropna().empty:
            s = df[col].dropna()
            stat_entry["Mean"] = round(float(s.mean()), 3)
            stat_entry["Std Dev"] = round(float(s.std()), 3)
            stat_entry["Min"] = round(float(s.min()), 3)
            stat_entry["Median"] = round(float(s.median()), 3)
            stat_entry["Max"] = round(float(s.max()), 3)
            stat_entry["Skewness"] = round(float(s.skew()), 3) if len(s) > 2 else 0.0

        column_stats.append(stat_entry)

    summary_df = pd.DataFrame(column_stats)

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "summary_df": summary_df,
    }

def detect_outliers_iqr(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Detects outliers using Interquartile Range (IQR) method."""
    if col not in df.columns or not np.issubdtype(df[col].dtype, np.number):
        return pd.DataFrame()
    s = df[col].dropna()
    if len(s) == 0:
        return pd.DataFrame()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    return outliers

def clean_dataset(df: pd.DataFrame, remove_duplicates: bool = True, impute_numeric: str = "median") -> Tuple[pd.DataFrame, str]:
    """Cleans dataset according to chosen strategy."""
    cleaned_df = df.copy()
    report = []
    
    if remove_duplicates:
        dups = cleaned_df.duplicated().sum()
        if dups > 0:
            cleaned_df.drop_duplicates(inplace=True)
            report.append(f"Removed {dups} duplicate rows.")

    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        missing = cleaned_df[col].isna().sum()
        if missing > 0:
            if impute_numeric == "mean":
                fill_val = cleaned_df[col].mean()
            elif impute_numeric == "median":
                fill_val = cleaned_df[col].median()
            else:
                fill_val = 0
            cleaned_df[col].fillna(fill_val, inplace=True)
            report.append(f"Imputed {missing} missing values in '{col}' with {impute_numeric} ({round(fill_val, 2)}).")

    categorical_cols = cleaned_df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        missing = cleaned_df[col].isna().sum()
        if missing > 0:
            mode_val = cleaned_df[col].mode()[0] if not cleaned_df[col].mode().empty else "Unknown"
            cleaned_df[col].fillna(mode_val, inplace=True)
            report.append(f"Filled {missing} missing values in '{col}' with mode ('{mode_val}').")

    summary_msg = " | ".join(report) if report else "Dataset is clean! No missing values or duplicates found."
    return cleaned_df, summary_msg
