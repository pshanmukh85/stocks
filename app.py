import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

st.set_page_config(page_title="Live Intraday Stock AI", page_icon="⚡", layout="centered")

st.title("⚡ Live Intraday Stock AI")
st.caption("Predicts +10m, +30m, +1h, +3h, and today's closing price using 5-minute live candles.")

FEATURES = [
    "ret_1", "ret_2", "ret_6", "ret_12",
    "ema_12_ratio", "ema_36_ratio", "vwap_ratio",
    "from_day_open", "volatility_12", "vol_ratio",
    "rsi_14", "body_ratio", "day_progress"
]

HORIZONS = [
    ("10 min", 2, 10),
    ("30 min", 6, 30),
    ("1 hour", 12, 60),
    ("3 hours", 36, 180),
]


def resolve_ticker(query: str):
    if "." in query or query.startswith("^"):
        return query.upper(), query.upper()
    try:
        results = yf.Search(query, max_results=5).quotes
        stocks = [q for q in results if q.get("quoteType") == "EQUITY"]
        pick = stocks[0] if stocks else results[0]
        ticker = pick["symbol"]
        name = pick.get("shortname") or pick.get("longname") or ticker
        return ticker, name
    except Exception:
        return query.upper(), query.upper()


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"]).copy()


def build_features(df: pd.DataFrame, typical_bars: int) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df.index.date

    # Short-term momentum (5m, 10m, 30m, 1h)
    df["ret_1"] = df["Close"].pct_change(1)
    df["ret_2"] = df["Close"].pct_change(2)
    df["ret_6"] = df["Close"].pct_change(6)
    df["ret_12"] = df["Close"].pct_change(12)

    # Trend vs moving averages
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_36 = df["Close"].ewm(span=36, adjust=False).mean()
    df["ema_12_ratio"] = df["Close"] / ema_12 - 1
    df["ema_36_ratio"] = df["Close"] / ema_36 - 1

    # Intraday VWAP (Volume-Weighted Average Price)
    cum_vol = df.groupby("date")["Volume"].cumsum()
    cum_pv = (df["Close"] * df["Volume"]).groupby(df["date"]).cumsum()
    vwap = np.where(cum_vol > 0, cum_pv / cum_vol, df["Close"])
    df["vwap_ratio"] = df["Close"] / vwap - 1

    # Move since today's opening bell
    day_open = df.groupby("date")["Open"].transform("first")
    df["from_day_open"] = df["Close"] / day_open - 1

    # Volatility, volume spike, RSI, candle body
    df["volatility_12"] = df["ret_1"].rolling(12).std()
    df["vol_ratio"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1e-9)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["body_ratio"] = (df["Close"] - df["Open"]) / candle_range

    # How far along we are in the trading day (0.0 = open, 1.0 = close)
    bar_num = df.groupby("date").cumcount()
    df["day_progress"] = (bar_num / typical_bars).clip(0.0, 1.0)
    return df


def fit_pair(X: pd.DataFrame, y_ret: pd.Series):
    y_up = (y_ret > 0).astype(int)
    reg = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=30, random_state=42
    )
    reg.fit(X, y_ret)

    clf = None
    if y_up.nunique() == 2:
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=30, random_state=42
        )
        clf.fit(X, y_up)

    typical_move = float(y_ret.abs().quantile(0.75))
    return {"reg": reg, "clf": clf, "cap": max(typical_move * 2.5, 0.002)}


# Cache trained models for 30 minutes so live refreshes stay instant
@st.cache_resource(ttl=1800, show_spinner=False)
def train_intraday_models(ticker: str):
    raw = yf.download(ticker, period="60d", interval="5m", auto_adjust=True, progress=False)
    df = clean_df(raw)

    if df.empty or len(df) < 300:
        raise ValueError(
            f"Not enough 5-minute price data for '{ticker}'. "
            "For Indian stocks, add .NS (e.g., RELIANCE.NS, TCS.NS)."
        )

    typical_bars = max(int(df.groupby(df.index.date).size().median()), 10)
    df = build_features(df, typical_bars)

    models = {}

    # 1. Train models for +10m, +30m, +1h, +3h (same-day moves only)
    for label, steps, _ in HORIZONS:
        future_close = df.groupby("date")["Close"].shift(-steps)
        target_ret = (future_close / df["Close"]) - 1
        sub = df[FEATURES].copy()
        sub["target"] = target_ret
        sub = sub.dropna()
        if len(sub) >= 100:
            models[label] = fit_pair(sub[FEATURES], sub["target"])

    # 2. Train Closing Price model on completed past trading days only
    latest_date = df["date"].max()
    day_counts = df.groupby("date")["Close"].transform("count")
    past_full = df[(df["date"] < latest_date) & (day_counts >= int(0.8 * typical_bars))].copy()
    if len(past_full) >= 100:
        day_close = past_full.groupby("date")["Close"].transform("last")
        past_full["target_close"] = (day_close / past_full["Close"]) - 1
        sub = past_full[past_full["day_progress"] < 0.98][FEATURES + ["target_close"]].dropna()
        if len(sub) >= 100:
            models["Closing Price"] = fit_pair(sub[FEATURES], sub["target_close"])

    currency_map = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}
    try:
        curr = yf.Ticker(ticker).fast_info.get("currency", "")
    except Exception:
        curr = ""
    sym = currency_map.get(curr, f"{curr} " if curr else "")

    return {"models": models, "typical_bars": typical_bars, "sym": sym, "curr": curr}


def predict_from_live(ticker: str, bundle: dict):
    # Fetch only the last 5 days of 5-minute candles for fast live updates
    raw = yf.download(ticker, period="5d", interval="5m", auto_adjust=True, progress=False)
    live_df = clean_df(raw)
    if live_df.empty:
        raise ValueError("Could not fetch live candles right now. Try refreshing again.")

    live_df = build_features(live_df, bundle["typical_bars"])
    latest_X = live_df[FEATURES].iloc[[-1]]
    latest_price = float(live_df["Close"].iloc[-1])
    latest_ts = live_df.index[-1]

    if latest_ts.tzinfo is not None:
        age_mins = (pd.Timestamp.now(tz=latest_ts.tz) - latest_ts).total_seconds() / 60
    else:
        age_mins = 0.0

    results = []
    ordered_keys = [h[0] for h in HORIZONS] + ["Closing Price"]
    for label in ordered_keys:
        if label not in bundle["models"]:
            continue
        m = bundle["models"][label]
        pred_ret = float(np.clip(m["reg"].predict(latest_X)[0], -m["cap"], m["cap"]))
        prob_up = float(m["clf"].predict_proba(latest_X)[0][1]) if m["clf"] else (0.55 if pred_ret > 0 else 0.45)

        if prob_up >= 0.53 and pred_ret > 0:
            direction, conf = "UP", prob_up * 100
        elif prob_up <= 0.47 and pred_ret < 0:
            direction, conf = "DOWN", (1 - prob_up) * 100
        else:
            direction, conf = "FLAT", max(prob_up, 1 - prob_up) * 100

        results.append({
            "horizon": label,
            "price": latest_price * (1 + pred_ret),
            "pct": pred_ret,
            "direction": direction,
            "conf": conf,
        })

    return live_df, latest_price, latest_ts, age_mins, results


# --- Search Form ---
if "active_ticker" not in st.session_state:
    st.session_state.active_ticker = None
    st.session_state.active_name = None

with st.form("search_form"):
    c1, c2 = st.columns([3, 1])
    query = c1.text_input("Stock name or ticker", placeholder="e.g., RELIANCE.NS, TCS.NS, Apple, Nvidia")
    submitted = c2.form_submit_button("Start AI", use_container_width=True)

if submitted and query.strip():
    ticker, name = resolve_ticker(query.strip())
    st.session_state.active_ticker = ticker
    st.session_state.active_name = name

auto_refresh = st.toggle("Auto-refresh live prices every 60 seconds", value=False)
run_every = "60s" if auto_refresh else None

# --- Live Prediction Dashboard ---
if st.session_state.active_ticker:
    ticker = st.session_state.active_ticker
    name = st.session_state.active_name

    with st.spinner(f"Training 5 intraday AIs on 60 days of 5-min data for {name} ({ticker})..."):
        try:
            bundle = train_intraday_models(ticker)
        except Exception as e:
            st.error(str(e))
            st.stop()

    @st.fragment(run_every=run_every)
    def live_panel():
        top_left, top_right = st.columns([3, 1])
        top_left.subheader(f"{name} ({ticker})")
        if top_right.button("🔄 Refresh Now", use_container_width=True):
            st.rerun(scope="fragment")

        try:
            live_df, latest_price, latest_ts, age_mins, preds = predict_from_live(ticker, bundle)
        except Exception as e:
            st.error(str(e))
            return

        sym = bundle["sym"]
        ts_str = latest_ts.strftime("%d %b %Y, %I:%M %p")
        status_note = "🟢 Market active" if age_mins <= 20 else "⏸️ Market closed or delayed feed"
        st.caption(f"Latest 5-min candle: **{ts_str}**  |  {status_note}")

        st.metric("Current / Latest Price", f"{sym}{latest_price:,.2f}")

        # Show all 5 timeframe cards
        cols = st.columns(len(preds))
        for col, p in zip(cols, preds):
            col.metric(
                label=p["horizon"],
                value=f"{sym}{p['price']:,.2f}",
                delta=f"{p['pct']:+.2%} ({p['direction']})"
            )

        # Clean summary table
        table_df = pd.DataFrame([
            {
                "Timeframe": p["horizon"],
                "Predicted Price": f"{sym}{p['price']:,.2f}",
                "Expected Move": f"{p['pct']:+.2%}",
                "Signal": p["direction"],
                "Confidence": f"{p['conf']:.1f}%",
            }
            for p in preds
        ])
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        # Plot last 3 hours of 5-min candles + forecast curve
        recent = live_df["Close"].tail(36)
        naive_idx = recent.index.tz_localize(None)
        last_t = naive_idx[-1]

        pred_map = {p["horizon"]: p["price"] for p in preds}
        f_times = [last_t]
        f_prices = [latest_price]
        for label, _, mins in HORIZONS:
            if label in pred_map:
                f_times.append(last_t + pd.Timedelta(minutes=mins))
                f_prices.append(pred_map[label])

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(naive_idx, recent.values, marker="o", markersize=3, label="Recent 5-min Prices")
        ax.plot(f_times, f_prices, linestyle="--", marker="o", color="orange", linewidth=2, label="AI Forecast (+10m to +3h)")

        if "Closing Price" in pred_map:
            ax.axhline(
                pred_map["Closing Price"], linestyle=":", color="green", linewidth=1.8,
                label=f"Est. Closing Price: {sym}{pred_map['Closing Price']:,.2f}"
            )

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_ylabel(f"Price ({bundle['curr'] or 'Currency'})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption("Educational estimate only — short-term intraday moves are noisy and not financial advice.")

    live_panel()
