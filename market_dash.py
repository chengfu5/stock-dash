import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# 1. CORE LOGIC (Copied & Adapted from your script)
# ==========================================

@st.cache_data(ttl=3600) # Cache data for 1 hour to prevent constant re-downloading
def get_data(ticker):
    try:
        df = yf.download(ticker, start="2020-01-01", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # --- Feature Engineering ---
        # 1. Momentum (RSI)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # 2. Trend (SMA Ratio)
        df['SMA_15'] = df['Close'].rolling(window=15).mean()
        df['SMA_Ratio'] = df['Close'] / df['SMA_15']

        # 3. Volume (OBV Slope)
        df['Direction'] = np.sign(df['Close'].diff())
        df['OBV'] = (df['Direction'] * df['Volume']).cumsum()
        df['OBV_Slope'] = df['OBV'].diff(5)

        # 4. Volatility (ATR %)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        df['True_Range'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = df['True_Range'].rolling(window=14).mean()
        df['ATR_Pct'] = df['ATR'] / df['Close']

        # 5. Seasonality
        df['Day_of_Week'] = df.index.dayofweek

        # Target (5-Day Lookahead)
        prediction_window = 5
        df['Target'] = (df['Close'].shift(-prediction_window) > df['Close']).astype(int)
        df['Return_1d'] = df['Close'].pct_change(1)

        features = ['RSI', 'SMA_Ratio', 'OBV_Slope', 'ATR_Pct', 'Day_of_Week']
        df.dropna(inplace=True)
        return df, features
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None, None

def train_model(df, features):
    # Train on ALL data for the "Live" prediction
    X = df[features]
    y = df['Target']
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = xgb.XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_scaled, y)
    
    return model, scaler

def get_manual_signal(rsi, sma_ratio):
    # Logic: Buy Dip (<40) or Momentum (>SMA & RSI>50)
    if (sma_ratio > 1.01 and 30 < rsi < 70) or (rsi < 40):
        return "BUY", "green"
    elif sma_ratio < 0.99 or rsi > 75:
        return "SELL", "red"
    else:
        return "HOLD", "gray"

# ==========================================
# 2. DASHBOARD UI
# ==========================================

st.set_page_config(page_title="Stock Learner AI", layout="wide")

# --- SIDEBAR ---
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Enter Ticker Symbol", value="NVDA").upper()
st.sidebar.markdown("---")

st.sidebar.write(f"**Today's Date:** {datetime.now().strftime('%Y-%m-%d')}")
st.sidebar.info("This model uses XGBoost with 5 uncorrelated features (RSI, Trend, Volume, Volatility, Seasonality) to predict 5-day trends.")

# --- MAIN CONTENT ---
st.title(f"📈 {ticker} AI Prediction Dashboard")

# 1. Load Data
df, features = get_data(ticker)

if df is not None:
    # [NEW] Get Market Data Date
    latest_date = df.index[-1].strftime('%A, %B %d, %Y')
    st.markdown(f"#### Market Data as of: **{latest_date}**")

    # Train Model Live
    model, scaler = train_model(df, features)
    
    # Get Latest Data Point
    latest_row = df.iloc[-1]
    latest_scaled = scaler.transform(df.iloc[[-1]][features])
    
    # Make Prediction
    prob_up = model.predict_proba(latest_scaled)[0][1]
    
    # Determine Signal (The "Reluctant Seller" Logic)
    if prob_up > 0.60:
        signal = "BUY"
        color = "green"
    elif prob_up < 0.25:
        signal = "SELL"
        color = "red"
    else:
        signal = "HOLD"
        color = "orange"

    # --- TOP METRICS ROW ---
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Current Price", f"${latest_row['Close']:.2f}", f"{latest_row['Return_1d']*100:.2f}%")
    
    with col2:
        st.metric("AI Confidence (Up)", f"{prob_up:.1%}")
    
    with col3:
        # Display Signal with custom HTML styling for color
        st.markdown(f"""
            <div style="text-align: center;">
                <p style="font-size: 14px; margin-bottom: 0px;">AI Recommendation</p>
                <h2 style="color: {color}; margin-top: 0px;">{signal}</h2>
            </div>
            """, unsafe_allow_html=True)
            
    #with col4:
        #man_sig, man_color = get_manual_signal(latest_row['RSI'], latest_row['SMA_Ratio'])
        #st.markdown(f"""
            #<div style="text-align: center;">
                #<p style="font-size: 14px; margin-bottom: 0px;">Manual Strategy</p>
                #<h3 style="color: {man_color}; margin-top: 0px;">{man_sig}</h3>
            #</div>
            #""", unsafe_allow_html=True)

    st.markdown("---")

    # --- TABS FOR ANALYSIS ---
    tab1, tab2, tab3 = st.tabs(["📊 Interactive Charts", "🧠 Model Logic", "🔙 Backtest (Static)"])

    # TAB 1: CHARTS
    with tab1:
        st.subheader("Price History & Indicators")
        
        # Plotly Candle Chart
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=df.index,
                        open=df['Open'], high=df['High'],
                        low=df['Low'], close=df['Close'], name='Price'))
        
        # Add SMA
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_15'], mode='lines', name='SMA 15', line=dict(color='orange')))
        
        fig.update_layout(height=500, xaxis_rangeslider_visible=False, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        
        # Indicators
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.caption("Relative Strength Index (RSI)")
            st.line_chart(df['RSI'][-100:])
        with col_chart2:
            st.caption("Volume Slope (OBV)")
            st.line_chart(df['OBV_Slope'][-100:])

    # TAB 2: MODEL LOGIC
    with tab2:
        st.subheader("Why did the AI make this decision?")
        
        # Feature Importance
        importances = model.feature_importances_
        feature_df = pd.DataFrame({'Feature': features, 'Importance': importances})
        feature_df = feature_df.sort_values(by='Importance', ascending=True)
        
        fig_imp = px.bar(feature_df, x='Importance', y='Feature', orientation='h', title="Feature Importance")
        st.plotly_chart(fig_imp, use_container_width=True)
        
        st.write("---")
        st.write("### Current Indicator Values")
        st.table(pd.DataFrame(latest_row[features]).T)

    # TAB 3: BACKTEST
    with tab3:
        st.subheader("Historical Performance (Static Split)")
        
        if st.button("Run Backtest Simulation"):
            # Simple Static Split Backtest for Speed
            test_size = int(len(df) * 0.2)
            test_data = df.iloc[-test_size:].copy()
            
            # Predict
            X_test = test_data[features]
            X_test_scaled = scaler.transform(X_test) # Use scaler fitted on full data (Simplified for dashboard speed)
            probs = model.predict_proba(X_test_scaled)[:, 1]
            
            # Strategy Logic
            ml_signals = []
            curr = 1
            for p in probs:
                if curr == 0 and p > 0.50: curr = 1
                elif p < 0.25: curr = 0
                ml_signals.append(curr)
            
            test_data['ML_Signal'] = ml_signals
            test_data['ML_Returns'] = test_data['Return_1d'] * test_data['ML_Signal']
            test_data['Buy_Hold'] = (1 + test_data['Return_1d']).cumprod() * 10000
            test_data['AI_Strategy'] = (1 + test_data['ML_Returns']).cumprod() * 10000
            
            # Plot
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(x=test_data.index, y=test_data['Buy_Hold'], name='Buy & Hold', line=dict(color='gray', dash='dash')))
            fig_bt.add_trace(go.Scatter(x=test_data.index, y=test_data['AI_Strategy'], name='AI Strategy', line=dict(color='green', width=2)))
            fig_bt.update_layout(title="Equity Curve ($10k Start)", template="plotly_dark")
            st.plotly_chart(fig_bt, use_container_width=True)
            
            final_bh = test_data['Buy_Hold'].iloc[-1]
            final_ai = test_data['AI_Strategy'].iloc[-1]
            st.success(f"Final AI Value: ${final_ai:,.2f}")
            st.info(f"Final Buy & Hold: ${final_bh:,.2f}")

else:
    st.warning("Please enter a valid ticker symbol.")