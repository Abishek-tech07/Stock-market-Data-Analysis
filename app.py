# app.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from io import BytesIO

st.set_page_config(layout="wide", page_title="Stock Market Analysis Dashboard")

# ---------------------
# Helper functions
# ---------------------
@st.cache_data(ttl=60*30)
def fetch_data(ticker, period="1y", interval="1d"):
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    df.index = pd.to_datetime(df.index)
    df = df.rename_axis("Date").reset_index()
    # Flatten MultiIndex if exists
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ['_'.join([str(i) for i in col if i]) for col in df.columns]
    return df

def add_technical_indicators(df, close_col):
    df = df.copy()
    df['returns'] = df[close_col].pct_change()
    df['SMA20'] = df[close_col].rolling(20).mean()
    df['SMA50'] = df[close_col].rolling(50).mean()
    df['EMA20'] = df[close_col].ewm(span=20, adjust=False).mean()
    # RSI
    try:
        rsi = RSIIndicator(df[close_col], window=14)
        df['RSI14'] = rsi.rsi()
    except Exception:
        df['RSI14'] = np.nan
    # MACD
    try:
        macd = MACD(df[close_col])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
    except Exception:
        df['MACD'] = np.nan
        df['MACD_signal'] = np.nan
    # Bollinger Bands
    try:
        bb = BollingerBands(df[close_col], window=20, window_dev=2)
        df['BB_high'] = bb.bollinger_hband()
        df['BB_low'] = bb.bollinger_lband()
    except Exception:
        df['BB_high'] = np.nan
        df['BB_low'] = np.nan
    return df

def plot_candlestick(df, open_col, high_col, low_col, close_col, show_sma=True, show_bbands=True):
    fig = go.Figure(data=[go.Candlestick(
        x=df['Date'],
        open=df[open_col], high=df[high_col],
        low=df[low_col], close=df[close_col],
        name='candlestick'
    )])
    if show_sma and 'SMA20' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA20'], mode='lines', name='SMA20'))
        fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA50'], mode='lines', name='SMA50'))
    if show_bbands and 'BB_high' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_high'], mode='lines', name='BB_high', opacity=0.6))
        fig.add_trace(go.Scatter(x=df['Date'], y=df['BB_low'], mode='lines', name='BB_low', opacity=0.6))
    fig.update_layout(xaxis_rangeslider_visible=False)
    return fig

def plot_returns(df):
    tmp = df[['Date','returns']].copy()
    tmp['cumulative'] = (1 + tmp['returns'].fillna(0)).cumprod() - 1
    fig = px.line(tmp, x='Date', y='cumulative', title='Cumulative Returns')
    return fig

def download_dataframe_as_csv(df):
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    buffer.seek(0)
    return buffer

def simple_forecast(df, close_col, days_forward=5):
    df2 = df.copy().dropna().reset_index(drop=True)
    df2['lag1'] = df2[close_col].shift(1)
    df2['lag2'] = df2[close_col].shift(2)
    df2['lag3'] = df2[close_col].shift(3)
    df2['ma7'] = df2[close_col].rolling(7).mean().shift(1)
    df2 = df2.dropna().reset_index(drop=True)
    
    if len(df2) < 10:  # not enough data to train
        return [], None
    
    features = ['lag1','lag2','lag3','ma7']
    X = df2[features]
    y = df2[close_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=False)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    last_row = df2[features].iloc[-1].values.reshape(1, -1)
    preds = []
    current_features = last_row.flatten().tolist()
    for i in range(days_forward):
        pred = model.predict(np.array(current_features).reshape(1, -1))[0]
        preds.append(pred)
        current_features = [pred, current_features[0], current_features[1], np.mean([current_features[3], pred])]
    return preds, model

# ---------------------
# UI layout
# ---------------------
st.title("📈 Stock Market Analysis Dashboard (Streamlit)")

with st.sidebar:
    st.header("Controls")
    tickers_input = st.text_input("Ticker(s) (comma separated)", value="AAPL,MSFT,GOOGL")
    period = st.selectbox("Period", options=["3mo","6mo","1y","2y","5y","10y"], index=2)
    interval = st.selectbox("Interval", options=["1d","1wk","1mo"], index=0)
    show_ma = st.checkbox("Show Moving Averages (SMA)", value=True)
    show_bb = st.checkbox("Show Bollinger Bands", value=True)
    compare_mode = st.checkbox("Compare Stocks", value=False)
    show_forecast = st.checkbox("Show Simple Forecast (RandomForest)", value=False)
    forecast_days = st.slider("Forecast Days", min_value=1, max_value=14, value=5)

# parse tickers
tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
if len(tickers) == 0:
    st.error("Please enter at least one ticker symbol.")
    st.stop()

primary = tickers[0]
df = fetch_data(primary, period=period, interval=interval)
if df.empty:
    st.error(f"No data found for {primary}.")
    st.stop()

# Detect OHLC and Close dynamically
open_col = [c for c in df.columns if 'Open' in c][0]
high_col = [c for c in df.columns if 'High' in c][0]
low_col = [c for c in df.columns if 'Low' in c][0]
close_col = [c for c in df.columns if 'Close' in c][0]

df = add_technical_indicators(df, close_col)

# ---------------------
# Top metrics
# ---------------------
col1, col2, col3, col4 = st.columns(4)
latest = df.iloc[-1]

latest_close = latest[close_col]
previous_close = df[close_col].iloc[-2]
daily_change = (latest_close / previous_close - 1) * 100
volatility = df['returns'].std() * np.sqrt(252) * 100

col1.metric("Ticker", primary)
col2.metric("Latest Close", f"${latest_close:.2f}")
col3.metric("Daily % Change", f"{daily_change:.2f}%")
col4.metric("Volatility (30d σ)", f"{volatility:.2f}%")

# ---------------------
# Main charts
# ---------------------
st.subheader(f"{primary} Price Chart")
candlestick_fig = plot_candlestick(df, open_col, high_col, low_col, close_col, show_sma=show_ma, show_bbands=show_bb)
st.plotly_chart(candlestick_fig, use_container_width=True)

# Technical Indicators
st.markdown("### Technical Indicators")
ind_col1, ind_col2 = st.columns(2)
with ind_col1:
    if 'RSI14' in df.columns:
        date_col = [c for c in df.columns if 'Date' in c][0]
        fig_rsi = px.line(df, x=date_col, y='RSI14', title='RSI (14)')
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
        st.plotly_chart(fig_rsi, use_container_width=True)
with ind_col2:
    if 'MACD' in df.columns:
        date_col = [c for c in df.columns if 'Date' in c][0]
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df[date_col], y=df['MACD'], name='MACD'))
        fig_macd.add_trace(go.Scatter(x=df[date_col], y=df['MACD_signal'], name='MACD Signal'))
        st.plotly_chart(fig_macd, use_container_width=True)

# Returns & distribution
st.subheader("Returns & Distribution")
ret_fig = plot_returns(df)
st.plotly_chart(ret_fig, use_container_width=True)
st.plotly_chart(px.histogram(df.dropna(), x='returns', nbins=100, title="Daily Returns Distribution"), use_container_width=True)

# Compare multiple tickers
if compare_mode and len(tickers) > 1:
    st.subheader("Compare Stocks")
    combined = pd.DataFrame({'Date': df[date_col]})
    
    for t in tickers:
        dfi = fetch_data(t, period=period, interval=interval)
        if dfi.empty:
            st.warning(f"No data for {t}. Skipping.")
            continue
        
        # Flatten columns if multi-index
        if isinstance(dfi.columns, pd.MultiIndex):
            dfi.columns = ['_'.join([str(i) for i in col if i]) for col in dfi.columns]
        
        # Detect Close column dynamically
        close_col_i = [c for c in dfi.columns if 'Close' in c][0]
        
        # Keep only Date + Close
        dfi_subset = dfi[['Date', close_col_i]].rename(columns={close_col_i: t})
        
        # Merge with combined
        combined = combined.merge(dfi_subset, on='Date', how='left')
    
    combined = combined.set_index('Date').ffill().dropna()
    norm = (combined / combined.iloc[0]) - 1
    fig_cmp = px.line(norm, title="Normalized Returns (start at 0)")
    st.plotly_chart(fig_cmp, use_container_width=True)
    
    st.markdown("Correlation between returns")
    corr = combined.pct_change().corr()
    st.dataframe(corr.style.format("{:.3f}"))
    fig_heat = px.imshow(corr, text_auto=True, title="Return Correlation")
    st.plotly_chart(fig_heat, use_container_width=True)

# Forecasting
if show_forecast:
    st.subheader("Simple Price Forecast (toy model)")
    preds, model = simple_forecast(df, close_col, days_forward=forecast_days)
    if not preds:
        st.warning("Not enough data to generate forecast. Try increasing period or using a more active stock.")
    else:
        dates_pred = pd.date_range(start=df[date_col].iloc[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='B')
        pred_df = pd.DataFrame({'Date': dates_pred, 'Predicted_Close': preds})
        st.write(pred_df)
        fig_fore = go.Figure()
        fig_fore.add_trace(go.Scatter(x=df[date_col], y=df[close_col], name='Close'))
        fig_fore.add_trace(go.Scatter(x=pred_df['Date'], y=pred_df['Predicted_Close'], mode='markers+lines', name='Predicted'))
        st.plotly_chart(fig_fore, use_container_width=True)

# Data table & download
with st.expander("Show raw data"):
    st.dataframe(df.tail(200))
    csv_buffer = download_dataframe_as_csv(df)
    st.download_button("Download CSV", data=csv_buffer, file_name=f"{primary}_data.csv", mime="text/csv")

st.markdown("---")
st.markdown("#### Notes & Next steps")
st.markdown("""
- This app uses `yfinance` for historical price data and `ta` library for technical indicators.
- The forecasting model is a simple RandomForest regression on lag features (toy model).
- Next improvements: integrate sentiment, advanced ML models (LSTM/Transformer), deploy online, add portfolios.
""")
