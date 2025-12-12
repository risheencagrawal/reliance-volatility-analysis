import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ---------------------------
# Config / file paths
# ---------------------------
CSV_PATH = "RELI Historical Data (1).csv"   # change if needed
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Plot style (matplotlib default)
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12

# ---------------------------
# Helper functions
# ---------------------------
def clean_price_series(df, date_col="Date", price_col_candidates=None):
    """
    Accepts a dataframe and returns a Series indexed by datetime with float prices.
    Handles commas and different column names.
    """
    if price_col_candidates is None:
        price_col_candidates = ["Close", "Close*","Price", "Close/Last", "Adj Close", "Close/ Last"]
    # find a candidate column
    price_col = None
    for col in price_col_candidates:
        if col in df.columns:
            price_col = col
            break
    if price_col is None:
        # fallback: take the first numeric column other than Date
        for col in df.columns:
            if col.lower() != date_col.lower() and pd.api.types.is_object_dtype(df[col]):
                # try parseable
                try:
                    _ = df[col].str.replace(",","").astype(float)
                    price_col = col
                    break
                except Exception:
                    continue
        if price_col is None:
            raise ValueError("Could not find price column automatically. Check CSV headers.")
    # parse dates
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    # remove commas and percent signs
    ser = df[price_col].astype(str).str.replace(",","").str.replace("%","").str.strip()
    ser = pd.to_numeric(ser, errors="coerce")
    series = pd.Series(ser.values, index=df[date_col]).dropna()
    series = series.sort_index()  # ascending date
    series.name = "Close"
    return series

def compute_log_returns(price):
    # price: pd.Series indexed by datetime
    returns = np.log(price / price.shift(1)).dropna()
    returns.name = "LogReturn"
    return returns

def simulate_random_walk(S0, sigma, days, n_paths, dt=1/252):
    """
    Simple discrete random walk scaled to volatility.
    S_{t+1} = S_t * (1 + epsilon), epsilon ~ Normal(0, sigma*sqrt(dt))
    """
    paths = np.zeros((n_paths, days))
    for i in range(n_paths):
        shocks = np.random.normal(loc=0, scale=sigma*np.sqrt(dt), size=days)
        path = S0 * np.cumprod(1 + shocks)
        paths[i,:] = path
    return paths

def simulate_gbm(S0, mu, sigma, days, n_paths, dt=1/252):
    """
    Geometric Brownian Motion:
      S_t = S0 * exp((mu - 0.5*sigma^2)*t + sigma * W_t)
    Discretized Euler approx.
    """
    paths = np.zeros((n_paths, days))
    for i in range(n_paths):
        increments = np.random.normal(loc=(mu - 0.5*sigma**2)*dt,
                                      scale=sigma*np.sqrt(dt),
                                      size=days)
        log_path = np.cumsum(increments)
        paths[i,:] = S0 * np.exp(log_path)
    return paths

# ---------------------------
# Load & clean data
# ---------------------------
print("Loading CSV:", CSV_PATH)
df = pd.read_csv(CSV_PATH)

# Try to detect price column name; common candidate list
price_candidates = ["Close", "Price", "Close*","Adj Close","Last","Close/Last"]
price_series = clean_price_series(df, date_col="Date", price_col_candidates=price_candidates)

# Trim to a reasonable length (last ~3 years) if needed, or keep all
price_series = price_series.dropna()
print(f"Loaded {len(price_series)} price rows from {price_series.index.min().date()} to {price_series.index.max().date()}")

# ---------------------------
# Compute returns and stats
# ---------------------------
log_returns = compute_log_returns(price_series)
mu_hat = log_returns.mean() * 252          # annualized drift (log-returns)
sigma_hat = log_returns.std() * np.sqrt(252)  # annualized volatility

print(f"Estimated annualized drift (mu): {mu_hat:.4f}")
print(f"Estimated annualized volatility (sigma): {sigma_hat:.4f}")

# Save a small stats summary
summary_txt = OUTPUT_DIR / "summary.txt"
with open(summary_txt, "w") as f:
    f.write(f"Dates: {price_series.index.min().date()} to {price_series.index.max().date()}\n")
    f.write(f"Observations: {len(price_series)}\n")
    f.write(f"Annualized mu (log returns mean * 252): {mu_hat:.6f}\n")
    f.write(f"Annualized sigma (std * sqrt(252)): {sigma_hat:.6f}\n")

# ---------------------------
# Simulation parameters
# ---------------------------
days_to_simulate = len(price_series)  # simulate same number of days as historical
n_paths = 200                         # paths for visualization
S0 = float(price_series.iloc[0])      # start at beginning price for easier overlay
dt = 1/252

# Simulate Random Walk and GBM
np.random.seed(42)  # reproducible
rw_paths = simulate_random_walk(S0=S0, sigma=sigma_hat, days=days_to_simulate, n_paths=n_paths, dt=dt)
gbm_paths = simulate_gbm(S0=S0, mu=mu_hat, sigma=sigma_hat, days=days_to_simulate, n_paths=n_paths, dt=dt)

# ---------------------------
# Create time index for plotting
# ---------------------------
dates = pd.date_range(start=price_series.index[0], periods=days_to_simulate, freq='B')  # business days
# In case historical dates aren't continuous business days, we will use the actual price_series.index for overlay
hist_dates = price_series.index[:days_to_simulate]

# ---------------------------
# Plot: overlay sample of simulated paths and real prices
# ---------------------------
def plot_overlay(sim_paths, title, filename):
    plt.figure(figsize=(12,6))
    # plot a subset of simulated paths for clarity
    for i in range(min(50, sim_paths.shape[0])):
        plt.plot(range(sim_paths.shape[1]), sim_paths[i,:], color="gray", alpha=0.2)
    # plot median path
    median_path = np.median(sim_paths, axis=0)
    plt.plot(range(sim_paths.shape[1]), median_path, color="blue", lw=2, label="Median simulation")
    # plot historical price (aligned)
    hist_vals = price_series.values[:sim_paths.shape[1]]
    plt.plot(range(len(hist_vals)), hist_vals, color="red", lw=2.0, label="Reliance (real)")
    plt.title(title)
    plt.xlabel("Time (days)")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    outp = OUTPUT_DIR / filename
    plt.savefig(outp, dpi=300)
    plt.close()
    print("Saved:", outp)

plot_overlay(rw_paths, "Random Walk Simulations vs Reliance (overlay)", "overlay_random_walk.png")
plot_overlay(gbm_paths, "GBM Simulations vs Reliance (overlay)", "overlay_gbm.png")

# ---------------------------
# Plot: histogram of log returns (real vs normal fit)
# ---------------------------
plt.figure(figsize=(10,6))
plt.hist(log_returns, bins=60, density=True, alpha=0.6, label="Empirical log returns")
# Normal fit
x = np.linspace(log_returns.min(), log_returns.max(), 200)
pdf = norm.pdf(x, loc=log_returns.mean(), scale=log_returns.std())
plt.plot(x, pdf, 'r-', lw=2, label="Normal fit")
plt.title("Histogram of log returns (Reliance)")
plt.xlabel("Log return")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
hist_file = OUTPUT_DIR / "hist_log_returns.png"
plt.savefig(hist_file, dpi=300)
plt.close()
print("Saved:", hist_file)

# ---------------------------
# Plot: rolling volatility vs realized volatility
# ---------------------------
rolling_window = 21  # trading ~1 month
realized_vol = log_returns.rolling(window=rolling_window).std() * np.sqrt(252)

plt.figure(figsize=(12,6))
plt.plot(realized_vol.index, realized_vol, label=f"Realized vol (rolling {rolling_window} days)", color='purple')
plt.hlines(sigma_hat, xmin=realized_vol.index.min(), xmax=realized_vol.index.max(), colors='grey', linestyles='--', label="Annualized sigma (estimate)")
plt.title("Rolling realized volatility vs estimated annual volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.legend()
plt.tight_layout()
rv_file = OUTPUT_DIR / "realized_volatility.png"
plt.savefig(rv_file, dpi=300)
plt.close()
print("Saved:", rv_file)

# ---------------------------
# Plot: sample few GBM paths normalized and overlay real returns (log scale)
# ---------------------------
plt.figure(figsize=(12,6))
for i in range(10):
    plt.plot(range(days_to_simulate), gbm_paths[i,:] / gbm_paths[i,0], alpha=0.7)
plt.plot(range(len(price_series.values[:days_to_simulate])), price_series.values[:days_to_simulate] / price_series.values[0], color='black', lw=2, label="Real normalized")
plt.title("Normalized GBM sample paths vs normalized Reliance price")
plt.xlabel("Time (days)")
plt.ylabel("Normalized Price")
plt.legend()
plt.tight_layout()
norm_file = OUTPUT_DIR / "normalized_gbm_vs_real.png"
plt.savefig(norm_file, dpi=300)
plt.close()
print("Saved:", norm_file)

# ---------------------------
# Save a small CSV of simulated median paths for reference
# ---------------------------
median_rw = pd.Series(np.median(rw_paths, axis=0), index=hist_dates[:rw_paths.shape[1]])
median_gbm = pd.Series(np.median(gbm_paths, axis=0), index=hist_dates[:gbm_paths.shape[1]])
sim_df = pd.DataFrame({"median_random_walk": median_rw.values, "median_gbm": median_gbm.values, "real_close": price_series.values[:days_to_simulate]})
sim_df.to_csv(OUTPUT_DIR / "simulated_medians_vs_real.csv", index=False)
print("Saved simulated medians CSV")

# ---------------------------
# Save a short report summary (text)
# ---------------------------
with open(OUTPUT_DIR / "short_report.txt", "w") as f:
    f.write("Short report - Reliance volatility project\n\n")
    f.write(f"Date range: {price_series.index.min().date()} to {price_series.index.max().date()}\n")
    f.write(f"Observations: {len(price_series)}\n")
    f.write(f"Annualized mu estimate: {mu_hat:.6f}\n")
    f.write(f"Annualized sigma estimate: {sigma_hat:.6f}\n")
    f.write("Notes:\n")
    f.write("- Simulated Random Walk & GBM using estimated mu & sigma from historical log returns.\n")
    f.write("- Compare overlay plots to inspect how simulations capture (or fail to capture) real market idiosyncrasies.\n")
    f.write("- Rolling volatility plot saved to realized_volatility.png\n")
print("Saved short report")

print("All done. Check the ./outputs/ directory for plots and CSVs.")