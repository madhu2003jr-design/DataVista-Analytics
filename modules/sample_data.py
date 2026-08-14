import pandas as pd
import numpy as np
from modules.data_engine import auto_clean_types

def get_ecommerce_data() -> pd.DataFrame:
    """Generates synthetic E-Commerce Sales dataset."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range(start="2024-01-01", periods=n, freq="D")
    categories = ["Electronics", "Fashion", "Home & Living", "Beauty", "Sports"]
    regions = ["North America", "Europe", "Asia-Pacific", "Latin America"]
    channels = ["Direct", "Organic Search", "Paid Ads", "Social Media", "Email"]

    data = {
        "Order_Date": np.random.choice(dates, n),
        "Category": np.random.choice(categories, n, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
        "Region": np.random.choice(regions, n),
        "Acquisition_Channel": np.random.choice(channels, n),
        "Quantity": np.random.randint(1, 10, n),
        "Unit_Price": np.round(np.random.uniform(15.0, 500.0, n), 2),
        "Discount_Pct": np.round(np.random.uniform(0.0, 0.3, n), 2),
        "Customer_Rating": np.round(np.random.uniform(2.5, 5.0, n), 1),
        "Shipping_Cost": np.round(np.random.uniform(5.0, 40.0, n), 2),
    }

    df = pd.DataFrame(data)
    df["Gross_Revenue"] = np.round(df["Quantity"] * df["Unit_Price"], 2)
    df["Net_Revenue"] = np.round(df["Gross_Revenue"] * (1 - df["Discount_Pct"]), 2)
    df["Profit_Margin_Pct"] = np.round(np.random.uniform(0.1, 0.45, n), 2)
    df["Profit"] = np.round(df["Net_Revenue"] * df["Profit_Margin_Pct"] - df["Shipping_Cost"], 2)
    df.sort_values("Order_Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return auto_clean_types(df)

def get_saas_churn_data() -> pd.DataFrame:
    """Generates synthetic SaaS Customer Churn dataset."""
    np.random.seed(101)
    n = 600
    plans = ["Basic", "Pro", "Enterprise"]
    data = {
        "Customer_ID": [f"CUST-{1000+i}" for i in range(n)],
        "Tenure_Months": np.random.randint(1, 48, n),
        "Subscription_Plan": np.random.choice(plans, n, p=[0.5, 0.35, 0.15]),
        "Monthly_Charges": np.round(np.random.uniform(29.0, 299.0, n), 2),
        "Support_Tickets_Opened": np.random.randint(0, 15, n),
        "Logins_Per_Month": np.random.randint(2, 90, n),
        "NPS_Score": np.random.randint(1, 11, n),
        "Feature_Usage_Score": np.round(np.random.uniform(10.0, 100.0, n), 1),
    }
    df = pd.DataFrame(data)
    churn_score = (
        (48 - df["Tenure_Months"]) * 0.02
        + df["Support_Tickets_Opened"] * 0.05
        - df["NPS_Score"] * 0.04
        - df["Logins_Per_Month"] * 0.005
    )
    churn_prob = 1 / (1 + np.exp(-churn_score))
    df["Churned"] = (np.random.uniform(0, 1, n) < churn_prob).astype(int)
    return auto_clean_types(df)

def get_financial_data() -> pd.DataFrame:
    """Generates synthetic Stock & Market Indicators dataset."""
    np.random.seed(202)
    n = 365
    dates = pd.date_range(start="2024-01-01", periods=n, freq="D")
    
    price = 150.0
    prices = []
    for _ in range(n):
        price += np.random.normal(0.2, 2.5)
        prices.append(max(price, 10.0))

    df = pd.DataFrame({
        "Date": dates,
        "Stock_Close_Price": np.round(prices, 2),
        "Trading_Volume": np.random.randint(100000, 5000000, n),
        "Volatilty_Index_VIX": np.round(np.random.uniform(12.0, 35.0, n), 2),
        "Interest_Rate_Pct": np.round(np.random.uniform(4.25, 5.5, n), 2),
        "Inflation_Rate_Pct": np.round(np.random.uniform(2.1, 3.8, n), 2),
        "Market_Sentiment_Score": np.round(np.random.uniform(-1.0, 1.0, n), 2)
    })
    return auto_clean_types(df)

def get_sample_datasets():
    return {
        "🛒 E-Commerce Sales & Profit": get_ecommerce_data(),
        "📉 SaaS Customer Churn": get_saas_churn_data(),
        "📈 Financial Stock & Economic Metrics": get_financial_data()
    }
