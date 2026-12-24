"""Live High-Probability Growth Screener. Run: streamlit run app.py"""
from datetime import datetime, time, timedelta, timezone
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

NIFTY = [f"{s}.NS" for s in (
    "RELIANCE TCS HDFCBANK ICICIBANK INFY SBIN LT BHARTIARTL ITC BAJFINANCE "
    "HINDUNILVR KOTAKBANK AXISBANK HCLTECH MARUTI SUNPHARMA TITAN M&M NTPC "
    "ULTRACEMCO ASIANPAINT WIPRO POWERGRID ADANIENT TATASTEEL").split()]
US = ("AAPL NVDA MSFT AMZN META GOOGL TSLA AMD AVGO NFLX CRM ORCL ADBE INTC "
      "QCOM MU CSCO IBM JPM V MA COST LLY UNH WMT").split()
MIN_LABELED_ROWS = 750


# ---------- Data ----------
@st.cache_data(ttl=900, show_spinner=False)
def download(tickers: tuple) -> dict:
    raw = yf.download(list(tickers), period="10y", auto_adjust=True,
                      group_by="ticker", threads=True, progress=False)
    out = {}
    for t in tickers:
        if t in raw.columns.get_level_values(0):
            df = raw[t].dropna(subset=["Close", "High", "Low", "Volume"])
            if not df.empty:
                out[t] = df
    return out


def completed_bars(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Drop today's unfinished candle so partial volume/range can't distort features."""
    indian = ticker.endswith((".NS", ".BO"))
    now = datetime.now(ZoneInfo("Asia/Kolkata" if indian else "America/New_York"))
    close_at = time(15, 45) if indian else time(16, 15)
    if df.index[-1].date() == now.date() and now.time() < close_at:
        return df.iloc[:-1]
    return df


# ---------- Features and target ----------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 5, 10, 20):
        f[f"ret_{n}"] = c.pct_change(n)
    for n in (5, 10, 20, 50, 200):
        f[f"sma_{n}"] = c / c.rolling(n).mean() - 1

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["rsi"] = 100 * gain / (gain + loss)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd"], f["macd_hist"] = macd / c, (macd - signal) / c

    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = (c - (mid - 2 * sd)) / (4 * sd)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    f["vol_ratio"] = v / v.rolling(20).mean()
    return f.replace([np.inf, -np.inf], np.nan)


def make_target(close: pd.Series, horizon: int, gain: float) -> pd.Series:
    """1 if the highest close in days t+1..t+H reaches the target; NaN for the last H rows."""
    future_max = close[::-1].rolling(horizon).max()[::-1].shift(-1)
    y = (future_max >= close * (1 + gain)).astype(float)
    return y.where(future_max.notna())


# ---------- Model ----------
def fit_calibrated(X: pd.DataFrame, y: pd.Series, horizon: int):
    """Chronological folds with an H-day gap, so training labels never overlap calibration."""
    splits = [(tr, cal) for tr, cal in TimeSeriesSplit(n_splits=4, gap=horizon).split(X)
              if y.iloc[tr].nunique() == 2 and y.iloc[cal].nunique() == 2]
    if not splits:
        return None
    base = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
                         reg_lambda=5.0, eval_metric="logloss", n_jobs=2, random_state=42)
    model = CalibratedClassifierCV(base, method="sigmoid", cv=splits, ensemble=True)
    return model.fit(X, y)


@st.cache_data(ttl=900, show_spinner=False, max_entries=500)
def score_ticker(df: pd.DataFrame, horizon: int, gain: float):
    X = make_features(df)
    data = X.assign(y=make_target(df["Close"], horizon, gain))
    labeled = data.dropna()
    latest = X.iloc[[-1]]
    if len(labeled) < MIN_LABELED_ROWS or latest.isna().any(axis=None):
        return None

    cols = list(X.columns)
    cut = int(len(labeled) * 0.8)
    train, test = labeled.iloc[:cut - horizon], labeled.iloc[cut:]  # purge H rows
    test_model = fit_calibrated(train[cols], train["y"].astype(int), horizon)
    live_model = fit_calibrated(labeled[cols], labeled["y"].astype(int), horizon)
    if test_model is None or live_model is None:
        return None

    return {
        "prob": float(live_model.predict_proba(latest)[0, 1]),
        "test_prob": test_model.predict_proba(test[cols])[:, 1],
        "test_y": test["y"].to_numpy(),
        "as_of": df.index[-1].date(),
    }


def test_stats(result: dict, threshold: float, horizon: int) -> dict:
    hits = result["test_prob"] >= threshold
    positions = np.flatnonzero(hits)
    episodes, last = 0, -horizon
    for p in positions:  # count signals whose forward windows don't overlap
        if p - last >= horizon:
            episodes, last = episodes + 1, p
    return {
        "precision": float(result["test_y"][hits].mean()) if len(positions) else np.nan,
        "signals": len(positions),
        "episodes": episodes,
        "base_rate": float(result["test_y"].mean()),
    }


# ---------- News and FinBERT ----------
@st.cache_resource(show_spinner="Loading FinBERT...")
def load_finbert():
    from transformers import pipeline
    return pipeline("text-classification", model="ProsusAI/finbert", top_k=None)


def fetch_headlines(ticker: str) -> list:
    items = []
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    try:
        for n in yf.Ticker(ticker).news or []:
            c = n.get("content", n)
            when = pd.to_datetime(c.get("pubDate"), utc=True, errors="coerce")
            if pd.isna(when) and n.get("providerPublishTime"):
                when = pd.to_datetime(n["providerPublishTime"], unit="s", utc=True)
            link = (c.get("canonicalUrl") or {}).get("url") or c.get("link", "")
            if c.get("title") and pd.notna(when) and when >= cutoff:
                items.append({"title": c["title"], "link": link, "source": "Yahoo"})
    except Exception:
        pass  # Google News is still tried
    try:
        symbol = ticker.split(".")[0]
        region = "hl=en-IN&gl=IN&ceid=IN:en" if ticker.endswith(".NS") else "hl=en-US&gl=US&ceid=US:en"
        url = f"https://news.google.com/rss/search?q={quote_plus(symbol + ' stock when:7d')}&{region}"
        feed = feedparser.parse(requests.get(url, timeout=8).content)
        items += [{"title": e.title, "link": e.link, "source": "Google News"}
                  for e in feed.entries[:15]]
    except Exception:
        pass
    unique = {i["title"].lower(): i for i in items}
    return list(unique.values())[:20]


@st.cache_data(ttl=900, show_spinner=False)
def news_sentiment(ticker: str):
    """Mean of P(positive) - P(negative) across headlines."""
    items = fetch_headlines(ticker)
    if not items:
        return None, []
    outputs = load_finbert()([i["title"] for i in items], truncation=True, batch_size=16)
    for item, scores in zip(items, outputs):
        p = {s["label"].lower(): s["score"] for s in scores}
        item["score"] = p["positive"] - p["negative"]
    return float(np.mean([i["score"] for i in items])), items


def describe(score):
    if score is None:
        return "No news", "Technical only"
    if score < -0.15:
        return "Bearish", "News Warning"
    if score > 0.15:
        return "Bullish", "Aligned Bullish"
    return "Neutral", "Neutral News"


# ---------- UI ----------
st.set_page_config(page_title="Growth Screener", layout="wide")
st.title("Live High-Probability Growth Screener")
st.warning("Probabilities reflect historical patterns. They are not financial advice "
           "or guaranteed returns.")

with st.sidebar:
    choice = st.selectbox("Watchlist", ["NIFTY 50 (top 25)", "US Tech / S&P Leaders", "Custom Tickers"])
    if choice == "Custom Tickers":
        text = st.text_input("Tickers, comma-separated", "AAPL, RELIANCE.NS")
        tickers = tuple(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
    else:
        tickers = tuple(NIFTY if choice.startswith("NIFTY") else US)
    gain_pct = st.slider("Minimum Growth Target (%)", 1.0, 20.0, 5.0, 0.5)
    min_prob = st.slider("Minimum Probability (%)", 50, 85, 60) / 100
    horizon = st.select_slider("Horizon (Trading Days)", [5, 10, 15, 20], value=15)
    top_n = st.slider("Stocks to check with FinBERT", 5, 8, 8)
    scan = st.button("Scan Live Market", type="primary", width="stretch")

settings = (tickers, gain_pct, horizon)

if scan and tickers:
    bar = st.progress(0.0, "Downloading prices...")
    results, skipped = {}, []
    try:
        prices = download(tickers)
    except Exception as e:
        st.error(f"Price download failed: {e}. Try again in a few minutes.")
        st.stop()
    for i, t in enumerate(tickers, 1):
        bar.progress(i / len(tickers), f"Modelling {t} ({i}/{len(tickers)})")
        try:
            df = completed_bars(prices[t], t)
            res = score_ticker(df, horizon, gain_pct / 100)
            if res is None:
                skipped.append(f"{t} (not enough history or classes)")
            else:
                res.update(price=float(prices[t]["Close"].iloc[-1]), history=prices[t].tail(300))
                results[t] = res
        except Exception as e:
            skipped.append(f"{t} ({type(e).__name__})")
    bar.empty()
    st.session_state.scan = {"settings": settings, "results": results, "skipped": skipped,
                             "time": datetime.now(ZoneInfo("Asia/Kolkata"))}

state = st.session_state.get("scan")
if not state:
    st.info("Choose your settings, then select Scan Live Market.")
    st.stop()
if state["settings"] != settings:
    st.info("Watchlist, target or horizon changed. Scan again to update.")
    st.stop()
if state["skipped"]:
    st.caption("Skipped: " + ", ".join(state["skipped"]))
results = state["results"]
if not results:
    st.error("No tickers could be scored. Check the symbols and your connection.")
    st.stop()

ranked = sorted(results, key=lambda t: results[t]["prob"], reverse=True)
passing = [t for t in ranked if results[t]["prob"] >= min_prob]
shown = passing or ranked[:5]

news = {}
if passing:
    with st.spinner("Scoring news for the top candidates..."):
        for t in passing[:top_n]:
            try:
                news[t] = news_sentiment(t)
            except Exception as e:
                st.warning(f"News check failed for {t}: {e}")
    st.subheader(f"{len(passing)} stocks meet your criteria")
else:
    st.subheader("No stocks currently meet your criteria")
    st.write("These are the 5 closest candidates. They are below your threshold.")

rows = []
for t in shown:
    r, s = results[t], test_stats(results[t], min_prob, horizon)
    if t in news:
        sentiment, status = describe(news[t][0])
    else:
        sentiment, status = "Not checked", "Technical only" if passing else "Below threshold"
    rows.append({
        "Ticker": t,
        "Last Price": r["price"],
        f"P(≥{gain_pct:g}% gain) %": 100 * r["prob"],
        "Test Precision %": 100 * s["precision"],
        "Test Base Rate %": 100 * s["base_rate"],
        "Signal Count": s["signals"],
        "Non-overlapping": s["episodes"],
        "News Sentiment": sentiment,
        "Status": status,
        "Features As Of": r["as_of"],
    })

table = pd.DataFrame(rows)
formats = {c: st.column_config.NumberColumn(format="%.1f") for c in table.columns if "%" in c}
formats["Last Price"] = st.column_config.NumberColumn(format="%.2f")
event = st.dataframe(table, width="stretch", hide_index=True, column_config=formats,
                     on_select="rerun", selection_mode="single-row")
st.caption(
    f"Scanned {state['time']:%d %b %Y %H:%M IST}. Precision: share of held-out days at or above "
    f"{min_prob:.0%} where the target was reached within {horizon} days (blank means no signals). "
    "Compare it with the base rate. Fewer than 10 non-overlapping signals is weak evidence. "
    "Precision comes from a model trained on the first 80%; the live model uses all labelled data.")

for t in news:
    if news[t][0] is not None and news[t][0] < -0.15:
        st.warning(f"{t}: Technical signal bullish, but news sentiment is negative.")

selected = event.selection.rows
ticker = shown[selected[0] if selected and selected[0] < len(shown) else 0]
st.subheader(ticker)
hist = results[ticker]["history"]
view = hist.tail(180)
fig = go.Figure(go.Candlestick(x=view.index, open=view["Open"], high=view["High"],
                               low=view["Low"], close=view["Close"], name="Price"))
for n in (20, 50):
    fig.add_scatter(x=view.index, y=hist["Close"].rolling(n).mean().tail(180), name=f"SMA {n}")
last_close = results[ticker]["price"]
fig.add_hline(y=last_close * (1 + gain_pct / 100), line_dash="dash",
              annotation_text=f"+{gain_pct:g}% from last price")
fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=20, b=0))
st.plotly_chart(fig, width="stretch")

if ticker in news:
    score, items = news[ticker]
    if items:
        st.write(f"Average news score: {score:+.2f} (-1 bearish, +1 bullish)")
        headlines = pd.DataFrame(items)[["score", "title", "source", "link"]]
        st.dataframe(headlines.sort_values("score"), width="stretch", hide_index=True,
                     column_config={"link": st.column_config.LinkColumn(display_text="Open")})
    else:
        st.write("No headlines found from the past 7 days.")
else:
    st.write("News is scored only for the top passing stocks.")
