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

# --- Visual/theme configuration (simple) ---
PRIMARY_COLOR = "#0b6cff"  # blue accent
BG_COLOR = "#f7fafc"
CARD_BG = "#ffffff"
HEADER_FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"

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
st.set_page_config(page_title="US Treasury Cheap/Rich Screener", layout="wide", page_icon="📈", initial_sidebar_state="expanded")

# inject a bit of CSS for a cleaner look
st.markdown(f"""
<style>
    .reportview-container {{ background: {BG_COLOR}; font-family: {HEADER_FONT}; }}
    header .title {{ color: {PRIMARY_COLOR}; }}
    .stApp > .main {{ padding: 1rem 2rem; }}
    .css-1d391kg {{ background-color: {CARD_BG}; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
    .stSidebar {{ background-color: {CARD_BG}; padding: 1rem; }}
</style>
""", unsafe_allow_html=True)

st.markdown(f"# 📈 US Treasuries: Cheap vs Rich Screener")
st.markdown("""
This app uses two simple methods to flag whether Treasury tenors are relatively **cheap** (yield above model/historical) or **rich** (yield below model/historical).
- Cross-sectional: spline-implied curve residual (actual - fitted)
- Time-series: z-score vs rolling historical mean/std

**Quick Z-Score Guide:**  
- **Positive z-score:** Yield > historical average → "cheap" (higher yield = lower price).  
- **Negative z-score:** Yield < historical average → "rich" (lower yield = higher price).  
- See sidebar for full details.
""")

with st.sidebar:
    st.header("Settings")
    history_days = st.number_input("Historical lookback (days)", min_value=30, max_value=2000, value=252, step=10)
    rolling_days = st.number_input("Rolling window (days)", min_value=1, max_value=365, value=30, step=1)
    z_threshold = st.slider("Z-score threshold (abs) to flag", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    residual_threshold_bps = st.number_input("Residual threshold (bps) to flag", min_value=1, max_value=200, value=10, step=1)
    show_plots = st.checkbox("Show plots (per tenor)", value=True)
    
    st.markdown("---")
    with st.expander("Z-Score Definition & Interpretation"):
        st.markdown("""
        **Z-Score Formula:**  
        `z = (current_yield - historical_mean) / historical_std_dev`  
        - Calculated over the rolling historical window (last `history_days` days up to each date).  
        - For rolling screening, averaged across the `rolling_days` window.

        **Interpretation:**  
        - **Positive z-score (> threshold):** Yield is above historical average → bond is "cheap" (higher yield = lower price).  
        - **Negative z-score (< -threshold):** Yield is below historical average → bond is "rich" (lower yield = higher price).  
        - **Near zero:** Yield is at historical average → neutral.  
        - Higher absolute z-score indicates stronger deviation from normal.
        """)
    st.write("Data source: U.S. Treasury daily yield curve CSV")
    st.write(f"CSV URL: {TREASURY_CSV_URL}")

# small helper: style the results table for better readability
def _signal_bg_color(signal_val):
    colors = {
        'Strong Cheap': 'background-color: #b8f1b0; color: #064e12;',
        'Weak Cheap': 'background-color: #e6f7e8; color: #0a6b1a;',
        'Neutral': '',
        'Weak Rich': 'background-color: #fff0f0; color: #6b0a0a;',
        'Strong Rich': 'background-color: #f8b4b4; color: #4a0202;'
    }
    return colors.get(signal_val, '')

def _residual_style(v):
    try:
        if pd.isna(v):
            return ''
        return 'color: #0b6cff; font-weight: 600;' if v > 0 else 'color: #d62828; font-weight: 600;'
    except Exception:
        return ''

# Download data
with st.spinner("Downloading Treasury yield curve data..."):
    try:
        df = download_treasury_csv()
    except Exception as e:
        st.error(f"Failed to download treasury data: {e}")
        st.stop()

st.write(f"Data range: {df['DATE'].min().date()} — {df['DATE'].max().date()}")
#latest = df.iloc[-1]
#st.subheader(f"Latest yields: {latest['DATE'].date()}")
rolling_df = df.tail(rolling_days)  # Get last N days
st.subheader(f"Rolling yields (last {rolling_days} days): {rolling_df['DATE'].min().date()} — {rolling_df['DATE'].max().date()}")

# Gather available tenors (assume consistent across recent days; use the latest for tenors list)
labels, months = make_month_vector()
present_labels, _, _ = filter_available_tenors(rolling_df.iloc[-1])  # Use latest for tenor list

history_df = df.set_index('DATE').copy()

# Collect results across rolling days
all_results = []
for idx, row in rolling_df.iterrows():
    present_labels_day, present_months_day, present_yields_day = filter_available_tenors(row)
    # Cross-sectional spline fit for this day
    fitted_vals, residuals = fit_spline_and_residuals(present_months_day, present_yields_day, present_months_day)
    
    for label, m in zip(present_labels, months):  # Loop over all possible tenors
        if label in present_labels_day:
            actual_y = present_yields_day[present_labels_day.index(label)]
            idx_res = present_labels_day.index(label)
            residual = residuals[idx_res] if residuals is not None else np.nan
            residual_bps = residual * 100
        else:
            actual_y = np.nan; residual = np.nan; residual_bps = np.nan
        
        # Time-series z-score (rolling per day)
        if label in history_df.columns:
            series = history_df[label].loc[:row['DATE']].dropna()
            series_cut = series.tail(history_days)
            if len(series_cut) >= 10:
                mu = series_cut.mean()
                sigma = series_cut.std(ddof=0)
                z = (actual_y - mu) / sigma if sigma > 0 and not pd.isna(actual_y) else np.nan
            else:
                mu = np.nan; sigma = np.nan; z = np.nan
        else:
            mu = np.nan; sigma = np.nan; z = np.nan
        
        # Flags
        flag_z = "cheap" if (not pd.isna(z) and z > z_threshold) else ("rich" if (not pd.isna(z) and z < -z_threshold) else "neutral")
        flag_res = "cheap" if residual_bps > residual_threshold_bps else ("rich" if residual_bps < -residual_threshold_bps else "neutral")
        
        all_results.append({
            "date": row['DATE'],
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

# Combine flags function (moved here to be defined before use)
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

# Aggregate results per tenor across rolling days
agg_results = []
for label in present_labels:
    tenor_data = [r for r in all_results if r['tenor'] == label and not pd.isna(r['yield_%'])]
    if tenor_data:
        avg_yield = np.mean([r['yield_%'] for r in tenor_data])
        avg_z = np.mean([r['z_score'] for r in tenor_data if not pd.isna(r['z_score'])]) if any(not pd.isna(r['z_score']) for r in tenor_data) else np.nan
        avg_residual_bps = np.mean([r['residual_bps'] for r in tenor_data if not pd.isna(r['residual_bps'])]) if any(not pd.isna(r['residual_bps']) for r in tenor_data) else np.nan
        # Mode of combined signals
        signals = [combine_flags(pd.Series({'flag_z': r['flag_z'], 'flag_res': r['flag_res']})) for r in tenor_data]
        mode_signal = pd.Series(signals).mode().iloc[0] if signals else 'Neutral'
        agg_results.append({
            "tenor": label,
            "months": tenor_data[0]['months'],  # Same for all
            "avg_yield_%": avg_yield,
            "avg_z_score": avg_z,
            "avg_residual_bps": avg_residual_bps,
            "signal": mode_signal
        })

if not agg_results:
    st.error("No data found in rolling window.")
    st.stop()

res_df = pd.DataFrame(agg_results).set_index('tenor')

# Display table
st.subheader("Aggregated Screening results (rolling)")

# prepare display with styling
display_cols = ['months', 'avg_yield_%', 'avg_z_score', 'avg_residual_bps', 'signal']
styled = res_df[display_cols].copy()
styled_df = styled.style.map(lambda v: _signal_bg_color(v), subset=['signal'])
styled_df = styled_df.map(lambda v: _residual_style(v), subset=['avg_residual_bps'])
styled_df = styled_df.format({
    'months': '{:.1f}',
    'avg_yield_%': '{:.3f}',
    'avg_z_score': '{:.2f}',
    'avg_residual_bps': '{:.1f}'
})
st.dataframe(styled_df, height=480)

# Highlight top candidates side-by-side
top_cheap = res_df.sort_values('avg_z_score', ascending=False).head(5)
top_rich = res_df.sort_values('avg_z_score', ascending=True).head(5)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Top cheap (by avg z-score)")
    st.table(top_cheap[['avg_yield_%','avg_residual_bps','avg_z_score','signal']])
with col2:
    st.subheader("Top rich (by avg z-score)")
    st.table(top_rich[['avg_yield_%','avg_residual_bps','avg_z_score','signal']])

# Optional per-tenor plots
if show_plots:
    st.subheader("History & z-score plots (per tenor)")
    for tenor in res_df.index:
        if tenor in history_df.columns:
            series = history_df[tenor].dropna().tail(history_days*2)  # show more history for context
            fig, ax = plt.subplots(2,1, figsize=(10,3), sharex=True)
            ax[0].plot(series.index, series.values, label=f"{tenor} yield", color='#0b6cff')
            ax[0].axhline(series.tail(history_days).mean(), color='gray', linestyle='--', label='hist mean')
            ax[0].set_ylabel("Yield %")
            ax[0].legend(loc='upper left', fontsize='small')
            # z-score
            zseries = (series - series.tail(history_days).mean()) / series.tail(history_days).std(ddof=0)
            ax[1].plot(series.index, zseries, label='z-score', color='#d62828')
            ax[1].axhline(z_threshold, color='green', linestyle='--')
            ax[1].axhline(-z_threshold, color='red', linestyle='--')
            ax[1].set_ylabel("Z")
            ax[1].legend(loc='upper left', fontsize='small')
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

rolling_df = df.tail(rolling_days)  # Get last N days
st.subheader(f"Rolling yields (last {rolling_days} days): {rolling_df['DATE'].min().date()} — {rolling_df['DATE'].max().date()}")

st.markdown("**Notes / Limitations:**\n- This is a simple screening tool. 'Cheap' here is purely relative to either the fitted cross-sectional curve or historical distribution.\n- For trading decisions, consider liquidity, on-the-run/off-the-run status, repo costs, carry, and risk.\n- For production use, add error handling, caching, and data quality checks.")