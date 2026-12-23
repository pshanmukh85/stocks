import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Stock + News AI", page_icon="📈", layout="centered")

st.title("📈 Stock + News AI Predictor")
st.caption("Type any company name or ticker to get a next-trading-day estimate using 5 years of chart patterns plus live news.")

FINANCE_WORDS = {
    "surge": 2.5, "surges": 2.5, "surged": 2.5, "rally": 2.5, "rallies": 2.5,
    "beats": 2.5, "beat": 2.0, "upgrade": 2.5, "upgraded": 2.5, "bullish": 2.5,
    "profit": 2.0, "growth": 1.8, "record": 1.5, "dividend": 1.5, "buyback": 2.0,
    "plunge": -2.8, "plunges": -2.8, "crash": -3.0, "misses": -2.5, "miss": -2.0,
    "downgrade": -2.5, "downgraded": -2.5, "bearish": -2.5, "lawsuit": -2.2,
    "probe": -2.0, "slump": -2.5, "tumbles": -2.5, "falls": -1.5, "loss": -2.0,
    "debt": -1.5, "layoffs": -2.0, "warning": -2.0, "fine": -1.8
}


@st.cache_data(ttl=1800, show_spinner=False)
def run_prediction(query: str):
    # 1. Resolve stock name to ticker
    if "." in query:
        ticker = query.upper()
        company_name = ticker
    else:
        try:
            results = yf.Search(query, max_results=5).quotes
            stocks = [q for q in results if q.get("quoteType") == "EQUITY"]
            pick = stocks[0] if stocks else results[0]
            ticker = pick["symbol"]
            company_name = pick.get("shortname") or pick.get("longname") or ticker
        except Exception:
            ticker = query.upper()
            company_name = ticker

    # 2. Download 5 years of daily price data
    df = yf.download(ticker, period="5y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty or len(df) < 120:
        raise ValueError(
            f"Couldn't find enough price history for '{query}'. "
            "For Indian NSE stocks, try adding .NS (for example: RELIANCE.NS or TCS.NS)."
        )

    currency_map = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}
    try:
        curr = yf.Ticker(ticker).fast_info.get("currency", "")
    except Exception:
        curr = ""
    sym = currency_map.get(curr, f"{curr} " if curr else "")

    # 3. Build chart clues and train the Chart AI
    df["ret_1d"] = df["Close"].pct_change(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["ret_20d"] = df["Close"].pct_change(20)
    df["sma_10_ratio"] = df["Close"] / df["Close"].rolling(10).mean() - 1
    df["sma_50_ratio"] = df["Close"] / df["Close"].rolling(50).mean() - 1
    df["volatility"] = df["ret_1d"].rolling(20).std()
    df["vol_ratio"] = df["Volume"] / (df["Volume"].rolling(20).mean() + 1e-9)

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    body = df["Close"] - df["Open"]
    candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["body_ratio"] = body / candle_range

    features = [
        "ret_1d", "ret_5d", "ret_20d", "sma_10_ratio",
        "sma_50_ratio", "volatility", "vol_ratio", "rsi", "body_ratio"
    ]

    latest_features = df[features].iloc[[-1]]
    latest_price = float(df["Close"].iloc[-1])
    latest_date = df.index[-1].strftime("%d %b %Y")
    typical_daily_move = float(df["ret_1d"].abs().tail(20).mean())

    df["next_return"] = df["Close"].pct_change().shift(-1)
    df["target_up"] = (df["next_return"] > 0).astype(int)
    train_df = df[features + ["next_return", "target_up"]].dropna()

    X = train_df[features]
    dir_ai = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30, random_state=42
    )
    price_ai = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30, random_state=42
    )
    dir_ai.fit(X, train_df["target_up"])
    price_ai.fit(X, train_df["next_return"])

    chart_prob_up = float(dir_ai.predict_proba(latest_features)[0][1])
    chart_return = float(price_ai.predict(latest_features)[0])

    # 4. Fetch latest headlines from Yahoo Finance + Google News RSS
    headlines = []
    try:
        for item in (yf.Ticker(ticker).news or []):
            title = (item.get("content") or item).get("title")
            if title and title not in headlines:
                headlines.append(title.strip())
    except Exception:
        pass

    try:
        is_indian = ticker.endswith((".NS", ".BO"))
        gl, hl = ("IN", "en-IN") if is_indian else ("US", "en-US")
        url = (
            "https://news.google.com/rss/search?q="
            + urllib.parse.quote(f"{company_name} stock when:7d", safe="")
            + f"&hl={hl}&gl={gl}&ceid={gl}:en"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            root = ET.fromstring(resp.read())
        for item in root.iter("item"):
            title = item.findtext("title")
            if title:
                clean_title = title.rsplit(" - ", 1)[0].strip()
                if clean_title not in headlines:
                    headlines.append(clean_title)
    except Exception:
        pass

    headlines = headlines[:10]

    # 5. Score news mood (lightweight finance-tuned VADER)
    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update(FINANCE_WORDS)

    scored_news = []
    for title in headlines:
        val = sia.polarity_scores(title)["compound"]
        label = "POSITIVE" if val >= 0.12 else ("NEGATIVE" if val <= -0.12 else "NEUTRAL")
        scored_news.append((label, val, title))

    news_score = float(np.mean([s[1] for s in scored_news])) if scored_news else 0.0

    # 6. Combine Chart AI + News AI
    combined_prob = float(np.clip(chart_prob_up + 0.15 * news_score, 0.05, 0.95))
    combined_return = float(np.clip(
        chart_return + (news_score * 0.5 * typical_daily_move),
        -3 * typical_daily_move,
        3 * typical_daily_move
    ))
    predicted_price = latest_price * (1 + combined_return)

    if combined_prob >= 0.54 and combined_return > 0:
        verdict = "LIKELY UP"
        confidence = combined_prob * 100
    elif combined_prob <= 0.46 and combined_return < 0:
        verdict = "LIKELY DOWN"
        confidence = (1 - combined_prob) * 100
    else:
        verdict = "UNCERTAIN / MIXED"
        confidence = max(combined_prob, 1 - combined_prob) * 100

    return {
        "company_name": company_name,
        "ticker": ticker,
        "sym": sym,
        "curr": curr,
        "latest_price": latest_price,
        "latest_date": latest_date,
        "predicted_price": predicted_price,
        "combined_return": combined_return,
        "verdict": verdict,
        "confidence": confidence,
        "chart_prob_up": chart_prob_up,
        "news_score": news_score,
        "scored_news": scored_news,
        "recent": df["Close"].tail(30),
    }


# --- Website UI ---
with st.form("stock_form"):
    query = st.text_input(
        "Stock name or ticker",
        placeholder="e.g., Apple, Nvidia, RELIANCE.NS, TCS.NS"
    )
    submitted = st.form_submit_button("Predict Next Day", use_container_width=True)

if submitted:
    if not query.strip():
        st.warning("Type a stock name first.")
    else:
        with st.spinner("Checking 5-year chart patterns and reading latest news..."):
            try:
                res = run_prediction(query.strip())
            except Exception as e:
                st.error(str(e))
                st.stop()

        st.subheader(f"{res['company_name']} ({res['ticker']})")
        st.caption(f"Last market close: {res['latest_date']}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Last Close", f"{res['sym']}{res['latest_price']:,.2f}")
        col2.metric(
            "AI Estimate",
            f"{res['sym']}{res['predicted_price']:,.2f}",
            f"{res['combined_return']:+.2%}"
        )
        col3.metric("Verdict", res["verdict"], f"{res['confidence']:.1f}% conf.")

        news_label = (
            "Positive" if res["news_score"] >= 0.12
            else ("Negative" if res["news_score"] <= -0.12 else "Neutral")
        )
        st.info(
            f"**Chart AI:** {res['chart_prob_up']*100:.1f}% chance of going up  |  "
            f"**News Mood:** {news_label} ({res['news_score']:+.2f} across {len(res['scored_news'])} headlines)"
        )

        # Chart
        recent = res["recent"]
        next_day = recent.index[-1] + pd.tseries.offsets.BDay(1)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(recent.index, recent.values, marker="o", markersize=4, label="Last 30 Days")
        ax.plot(
            [recent.index[-1], next_day],
            [res["latest_price"], res["predicted_price"]],
            linestyle="--", color="orange", linewidth=2
        )
        ax.scatter(
            [next_day], [res["predicted_price"]],
            color="orange", s=90, zorder=5,
            label=f"AI Estimate: {res['sym']}{res['predicted_price']:,.2f}"
        )
        ax.set_ylabel(f"Price ({res['curr'] or 'Currency'})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Headlines
        if res["scored_news"]:
            st.markdown("### Headlines the AI Read")
            icons = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}
            for label, _, title in res["scored_news"][:6]:
                st.write(f"{icons.get(label, '⚪')} **{label}** — {title}")
        else:
            st.write("No recent news headlines found; estimate is based on charts only.")

        st.caption("Educational tool only — stock predictions are estimates, not financial advice.")
