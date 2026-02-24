import pandas as pd
import numpy as np
from math import log, sqrt, exp
from scipy.stats import norm


#  INPUTS 


CSV_FILE = "nvda_prices.csv"

SPOT_PRICE = 135.50        # NVDA current price (slide 7)
STRIKE_PRICE = 140.0      # Strike used in PPT
TIME_TO_EXPIRY_DAYS = 28  # Nov expiry ~ 28 days
RISK_FREE_RATE = 0.045    # 4.5% approx US rate
MARKET_OPTION_PRICE = 4.85   # PPT premium paid


# LOAD DATA


df = pd.read_csv(CSV_FILE)

prices = df["Close"]


# REALIZED VOLATILITY 


log_returns = np.log(prices / prices.shift(1))
daily_vol = log_returns.std()

annual_vol = daily_vol * sqrt(252)

avg_daily_move = prices.mean() * daily_vol

print("\n --- REALIZED VOLATILITY ")
print(f"Daily Volatility     : {daily_vol:.4f}")
print(f"Annualized Volatility: {annual_vol*100:.2f}%")
print(f"Avg Daily $ Move     : ${avg_daily_move:.2f}")


# BLACK SCHOLES MODEL 


T = TIME_TO_EXPIRY_DAYS / 365
sigma = annual_vol
S = SPOT_PRICE
K = STRIKE_PRICE
r = RISK_FREE_RATE

d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
d2 = d1 - sigma * sqrt(T)

call_price = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)


# GREEKS 


delta = norm.cdf(d1)
theta = (-S * norm.pdf(d1) * sigma / (2 * sqrt(T))
         - r * K * exp(-r * T) * norm.cdf(d2)) / 365

vega = S * norm.pdf(d1) * sqrt(T) / 100


# VOLATILITY RISK PREMIUM


vol_premium = MARKET_OPTION_PRICE - call_price
vol_premium_pct = (vol_premium / call_price) * 100


# STRESS TESTING (SLIDE 9)


scenarios = {
    "Bull Breakout":  (S + 5, sigma),
    "Sideways":       (S, sigma),
    "Volatility Crush": (S, sigma * 0.90),
    "Bear Shock":     (S - 5, sigma * 0.95)
}

print("\n --- BLACK SCHOLES FAIR VALUE ")
print(f"Model Price: ${call_price:.2f}")
print(f"Market Price: ${MARKET_OPTION_PRICE:.2f}")
print(f"Vol Premium: ${vol_premium:.2f} ({vol_premium_pct:.1f}%)")

print("\n --- GREEKS ")
print(f"Delta : {delta:.2f}")
print(f"Theta : ${theta:.2f} per day")
print(f"Vega  : ${vega:.2f} per 1% IV move")

print("\n --- STRESS TEST RESULTS ")

stress_results = {}

for name, (spot_s, vol_s) in scenarios.items():
    d1_s = (log(spot_s / K) + (r + 0.5 * vol_s**2) * T) / (vol_s * sqrt(T))
    d2_s = d1_s - vol_s * sqrt(T)

    stressed_price = spot_s * norm.cdf(d1_s) - K * exp(-r * T) * norm.cdf(d2_s)

    pnl = (stressed_price - MARKET_OPTION_PRICE) * 100

    stress_results[name] = pnl

    print(f"{name:18s}: ${pnl:.0f}")


# SUMMARY BLOCK 


print("\n --- FINAL DATA ")
print(f"Annualized HV        : {annual_vol*100:.2f}%")
print(f"BS Fair Value        : ${call_price:.2f}")
print(f"Delta                : {delta:.2f}")
print(f"Theta (daily)        : ${theta:.2f}")
print(f"Vega (1% IV)         : ${vega:.2f}")
print("Stress Test PnL:")
for k,v in stress_results.items():
    print(f"{k:18s}: ${v:.0f}")
