"""Exploratory analysis -> reports/figures/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from db import ROOT, query

OUT = ROOT / "reports/figures"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout(); plt.savefig(OUT / name, dpi=150); plt.close()


def main():
    df = query("SELECT * FROM orders_enriched")
    print(f"Rows: {len(df):,} | weeks {df.week.min()}-{df.week.max()} | "
          f"centers: {df.center_id.nunique()} | meals: {df.meal_id.nunique()}")
    print("Missing values:", int(df.isna().sum().sum()))
    print(df["num_orders"].describe().round(1).to_string())
    print("Skewness of num_orders:", round(df["num_orders"].skew(), 2), "(right-skewed -> model log1p)")

    weekly = df.groupby("week")["num_orders"].sum()
    plt.figure(figsize=(10, 4)); weekly.plot(); plt.title("Total weekly orders"); plt.ylabel("orders")
    save("weekly_total_orders.png")

    plt.figure(figsize=(8, 4)); sns.histplot(np.log1p(df["num_orders"]), bins=50)
    plt.title("Distribution of log(1 + orders)"); save("orders_distribution_log.png")

    plt.figure(figsize=(8, 4))
    df.groupby("category")["num_orders"].mean().sort_values().plot.barh()
    plt.title("Average orders per center-meal-week by category"); save("orders_by_category.png")

    plt.figure(figsize=(6, 4))
    df.groupby("cuisine")["num_orders"].mean().sort_values().plot.barh()
    plt.title("Average orders by cuisine"); save("orders_by_cuisine.png")

    promo = df.assign(promo=lambda d: d.emailer_for_promotion.astype(str) + "/" + d.homepage_featured.astype(str))
    plt.figure(figsize=(6, 4)); sns.barplot(data=promo, x="promo", y="num_orders", errorbar=None)
    plt.xlabel("emailer / homepage featured"); plt.title("Promotion effect on avg orders"); save("promotion_effect.png")

    df["discount_bucket"] = pd.cut(df["discount_pct"], [-np.inf, 0, 0.1, 0.2, np.inf],
                                   labels=["none", "<10%", "10-20%", "20%+"])
    plt.figure(figsize=(6, 4)); sns.barplot(data=df, x="discount_bucket", y="num_orders", errorbar=None)
    plt.title("Discount vs avg orders"); save("discount_effect.png")

    plt.figure(figsize=(7, 4)); sns.boxplot(data=df, x="center_type", y=np.log1p(df["num_orders"]))
    plt.ylabel("log(1+orders)"); plt.title("Orders by center type"); save("orders_by_center_type.png")
    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()
