import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("Assignment1-data.csv")


df.rename(columns={"Unnamed: 0": "Date"}, inplace=True)
df["Date"] = pd.to_datetime(df["Date"])

df["Prev_Close"] = df["Close"].shift(1)
df["Prev_High"] = df["High"].shift(1)
df["Prev_Low"] = df["Low"].shift(1)


df["TR"] = np.maximum(
    df["High"] - df["Low"],
    np.maximum(
        abs(df["High"] - df["Prev_Close"]),
        abs(df["Low"] - df["Prev_Close"])
    )
)


df["+DM"] = np.where(
    (df["High"] - df["Prev_High"]) > (df["Prev_Low"] - df["Low"]),
    np.maximum(df["High"] - df["Prev_High"], 0),
    0
)

df["-DM"] = np.where(
    (df["Prev_Low"] - df["Low"]) > (df["High"] - df["Prev_High"]),
    np.maximum(df["Prev_Low"] - df["Low"], 0),
    0
)


period = 14

# Rolling sums
df["TR14"] = df["TR"].rolling(period).sum()
df["+DM14"] = df["+DM"].rolling(period).sum()
df["-DM14"] = df["-DM"].rolling(period).sum()

# Directional Indicators
df["+DI14"] = 100 * (df["+DM14"] / df["TR14"])
df["-DI14"] = 100 * (df["-DM14"] / df["TR14"])

# DX and ADX
df["DX"] = 100 * abs(df["+DI14"] - df["-DI14"]) / (df["+DI14"] + df["-DI14"])
df["ADX"] = df["DX"].rolling(period).mean()

# Save output
df.to_csv("ADX_Output.csv", index=False)



# Drop rows with NaN values
plot_df = df.dropna()

# Plot only last 100 points for clarity
plot_df = plot_df.tail(100)

plt.figure(figsize=(14, 6))

# ADX (main signal)
plt.plot(
    plot_df["Date"],
    plot_df["ADX"],
    label="ADX",
    color="black",
    linewidth=2.5
)

# Directional Indicators (supporting signals)
plt.plot(
    plot_df["Date"],
    plot_df["+DI14"],
    label="+DI",
    color="green",
    linewidth=1.5,
    alpha=0.8
)

plt.plot(
    plot_df["Date"],
    plot_df["-DI14"],
    label="-DI",
    color="red",
    linewidth=1.5,
    alpha=0.8
)

# Reference levels
plt.axhline(20, linestyle="--", color="gray", alpha=0.6, label="Weak Trend (20)")
plt.axhline(40, linestyle="--", color="gray", alpha=0.6, label="Strong Trend (40)")

plt.title("ADX and Directional Indicators (14-period)", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Indicator Value")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
