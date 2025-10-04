#!/usr/bin/env python3
"""
treasury_screen.py
Streamlit app to screen US Treasuries for 'cheap' or 'rich' using:
 - cross-sectional curve fit deviations (spline)
 - time-series z-score vs history (rolling mean/std)
Data source: U.S. Treasury daily yield curve rates CSV (official)
"""
import io
import math
import requests
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import streamlit as st
import matplotlib.pyplot as plt

# --- Configuration ---
current_year = datetime.now().year
TREASURY_CSV_URL = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{current_year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={current_year}&page&_format=csv"
# Standard column-to-month mapping used by the Treasury CSV
TENOR_TO_MONTH = {
    "1 MO": 1/12,
    "2 MO": 2/12,
    "3 MO": 3/12,
    "6 MO": 6/12,
    "1 YR": 12,
    "2 YR": 24,
    "3 YR": 36,
    "5 YR": 60,
    "7 YR": 84,
    "10 YR": 120,
    "20 YR": 240,
    "30 YR": 360
}

# --- Utility functions ---
@st.cache_data(ttl=3600)
def download_treasury_csv(url=TREASURY_CSV_URL):
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.content.decode('utf-8')
    df = pd.read_csv(io.StringIO(data))
    # Standardize columns: Treasury uses e.g. '1 MO', '3 MO', '1 YR', '2 YR', etc.
    # Convert Date to datetime
    # Some datasets call the first column 'Date' or 'date'
    df.columns = [c.strip().upper() for c in df.columns] 
    
    #if 'Date' not in df.columns and 'date' in df.columns:
    #    df = df.rename(columns={'date': 'Date'})
    #df['Date'] = pd.to_datetime(df['Date'])
    #df = df.sort_values('Date').reset_index(drop=True)

    if "DATE" not in df.columns:
        raise ValueError(f"No DATE column found in CSV. Columns were: {df.columns}")

    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE').reset_index(drop=True)
    
    st.write("Available columns in data:", list(df.columns))
    #st.write("Latest row:", latest)
    return df

def make_month_vector():
    # returns two arrays: list of tenor labels present in TENOR_TO_MONTH and months as float
    labels = list(TENOR_TO_MONTH.keys())
    months = np.array([TENOR_TO_MONTH[l] for l in labels], dtype=float)
    return labels, months




def filter_available_tenors(df_row):
    # from a dataframe row, pick only columns present and non-NaN that match TENOR_TO_MONTH keys
    labels, months = make_month_vector()
    present = []
    present_months = []
    present_yields = []
    for label, m in zip(labels, months):
        if label in df_row.index:
            val = df_row[label]
            if not (pd.isna(val)):
                present.append(label)
                present_months.append(m)
                present_yields.append(float(val))
    return present, np.array(present_months), np.array(present_yields)

def fit_spline_and_residuals(months, yields, eval_months):
    # Fit a cubic spline to (months,yields) and evaluate at eval_months
    if len(months) < 3:
        return None, None
    try:
        cs = CubicSpline(months, yields, bc_type='natural')
        fitted = cs(eval_months)
        residuals = yields - fitted  # Note: yields array corresponds to eval_months in our usage
        return fitted, residuals
    except Exception as e:
        st.error(f"Spline fit failed: {e}")
        return None, None

# --- Streamlit UI ---
st.set_page_config(page_title="US Treasury Cheap/Rich Screener", layout="wide")
st.title("US Treasuries: Cheap vs Rich Screener")

st.markdown("""
This app uses two simple methods to flag whether Treasury tenors are relatively **cheap** (yield above model/historical) or **rich** (yield below model/historical).
- Cross-sectional: spline-implied curve residual (actual - fitted)
- Time-series: z-score vs rolling historical mean/std
""")

with st.sidebar:
    st.header("Settings")
    history_days = st.number_input("Historical lookback (days)", min_value=30, max_value=2000, value=252, step=10)
    z_threshold = st.slider("Z-score threshold (abs) to flag", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    residual_threshold_bps = st.number_input("Residual threshold (bps) to flag", min_value=1, max_value=200, value=10, step=1)
    show_plots = st.checkbox("Show plots (per tenor)", value=True)
    st.markdown("---")
    st.write("Data source: U.S. Treasury daily yield curve CSV")
    st.write(f"CSV URL: {TREASURY_CSV_URL}")

# Download data
with st.spinner("Downloading Treasury yield curve data..."):
    try:
        df = download_treasury_csv()
    except Exception as e:
        st.error(f"Failed to download treasury data: {e}")
        st.stop()

st.write(f"Data range: {df['DATE'].min().date()} — {df['DATE'].max().date()}")
latest = df.iloc[-1]
st.subheader(f"Latest yields: {latest['DATE'].date()}")

# Gather available tenors for latest date
labels, months = make_month_vector()
present_labels, present_months, present_yields = filter_available_tenors(latest)

# Cross-sectional spline fit (fit on available tenors and compute fitted at same points)
fitted_vals, residuals = fit_spline_and_residuals(present_months, present_yields, present_months)

# Time-series z-score: for each tenor compute rolling mean/std over history_days (or as available)
history_df = df.set_index('DATE').copy()
results = []
for label, m, actual_y in zip(present_labels, present_months, present_yields):
    # prepare series for label
    if label not in history_df.columns:
        # fallback: try small variations
        series = pd.Series(dtype=float)
    else:
        series = history_df[label].dropna()
    # use last history_days entries up to latest date
    series_cut = series.tail(history_days)
    if len(series_cut) >= 10:
        mu = series_cut.mean()
        sigma = series_cut.std(ddof=0)
        z = (actual_y - mu) / sigma if sigma > 0 else np.nan
    else:
        mu = np.nan; sigma = np.nan; z = np.nan

    # residual for cross-sectional
    idx = present_labels.index(label)
    residual = residuals[idx] if residuals is not None else np.nan  # actual - fitted
    residual_bps = residual * 100  # convert to basis points roughly (1% = 100 bps)

    # flags
    flag_z = "cheap" if (not pd.isna(z) and z > z_threshold) else ("rich" if (not pd.isna(z) and z < -z_threshold) else "neutral")
    flag_res = "cheap" if residual_bps > residual_threshold_bps else ("rich" if residual_bps < -residual_threshold_bps else "neutral")
    results.append({
        "tenor": label,
        "months": m,
        "yield_%": actual_y,
        "hist_mean_%": mu,
        "hist_std_%": sigma,
        "z_score": z,
        "residual_%": residual,
        "residual_bps": residual_bps,
        "flag_z": flag_z,
        "flag_res": flag_res
    })

#res_df = pd.DataFrame(results).set_index('tenor')
if results:
    res_df = pd.DataFrame(results).set_index('tenor')
else:
    st.error("No tenor data found — check column names in the Treasury CSV.")
    st.stop()

# Combine flags
def combine_flags(row):
    if row['flag_z'] == 'cheap' and row['flag_res'] == 'cheap':
        return 'Strong Cheap'
    if row['flag_z'] == 'rich' and row['flag_res'] == 'rich':
        return 'Strong Rich'
    if row['flag_z'] == 'cheap' or row['flag_res'] == 'cheap':
        return 'Weak Cheap'
    if row['flag_z'] == 'rich' or row['flag_res'] == 'rich':
        return 'Weak Rich'
    return 'Neutral'

res_df['signal'] = res_df.apply(combine_flags, axis=1)

# Display table
st.subheader("Screening results")
st.dataframe(res_df[['months','yield_%','hist_mean_%','hist_std_%','z_score','residual_bps','flag_z','flag_res','signal']], height=420)

# Highlight top candidates
st.subheader("Top cheap (by residual bps)")
top_cheap = res_df.sort_values('residual_bps', ascending=False).head(5)
st.table(top_cheap[['yield_%','residual_bps','z_score','signal']])

st.subheader("Top rich (by residual bps)")
top_rich = res_df.sort_values('residual_bps').head(5)
st.table(top_rich[['yield_%','residual_bps','z_score','signal']])

# Optional per-tenor plots
if show_plots:
    st.subheader("History & z-score plots (per tenor)")
    for tenor in res_df.index:
        if tenor in history_df.columns:
            series = history_df[tenor].dropna().tail(history_days*2)  # show more history for context
            fig, ax = plt.subplots(2,1, figsize=(8,4), sharex=True)
            ax[0].plot(series.index, series.values, label=f"{tenor} yield")
            ax[0].axhline(res_df.loc[tenor,'hist_mean_%'], color='gray', linestyle='--', label='hist mean')
            ax[0].set_ylabel("Yield %")
            ax[0].legend()
            # z-score
            zseries = (series - series.tail(history_days).mean()) / series.tail(history_days).std(ddof=0)
            ax[1].plot(series.index, zseries, label='z-score')
            ax[1].axhline(z_threshold, color='green', linestyle='--')
            ax[1].axhline(-z_threshold, color='red', linestyle='--')
            ax[1].set_ylabel("Z")
            ax[1].legend()
            st.pyplot(fig)

st.markdown("**Notes / Limitations:**\n- This is a simple screening tool. 'Cheap' here is purely relative to either the fitted cross-sectional curve or historical distribution.\n- For trading decisions, consider liquidity, on-the-run/off-the-run status, repo costs, carry, and risk.\n- For production use, add error handling, caching, and data quality checks.")
