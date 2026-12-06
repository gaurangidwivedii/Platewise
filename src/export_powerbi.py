"""Export CSVs for the Power BI dashboard -> reports/powerbi/

  orders.csv               enriched weekly orders (one row per center-meal-week)
  forecast_validation.csv  actual vs. model/baseline predictions for the held-out weeks

The model settings mirror src/model.py (same features, split and hyperparameters).
"""
import numpy as np
import pandas as pd
from db import ROOT, query
from model import build_features, fit_models, predict_all, split

OUT = ROOT / "reports/powerbi"
OUT.mkdir(parents=True, exist_ok=True)

PROMO = {(0, 0): "No promotion", (1, 0): "Email only", (0, 1): "Homepage only", (1, 1): "Email + Homepage"}


def export_orders():
    df = query("SELECT week, center_id, meal_id, category, cuisine, center_type, region_code, city_code, "
               "op_area, checkout_price, base_price, discount_pct, emailer_for_promotion, "
               "homepage_featured, num_orders FROM orders_enriched")
    df["promo_group"] = [PROMO[k] for k in zip(df.emailer_for_promotion, df.homepage_featured)]
    df["discount_bucket"] = pd.cut(df["discount_pct"], [-np.inf, 0, 0.1, 0.2, np.inf],
                                   labels=["1. None", "2. Under 10%", "3. 10-20%", "4. 20%+"]).astype(str)
    df["discount_pct"] = df["discount_pct"].round(4)
    df.to_csv(OUT / "orders.csv", index=False)
    print(f"orders.csv: {len(df):,} rows")


def export_forecasts():
    df = build_features()
    train, val, _ = split(df)
    log_m, poi_m = fit_models(train)
    preds = predict_all(train, val, log_m, poi_m)
    out = pd.DataFrame({
        "week": val["week"], "center_id": val["center_id"].astype(int), "meal_id": val["meal_id"].astype(int),
        "category": val["category"].astype(str), "cuisine": val["cuisine"].astype(str),
        "center_type": val["center_type"].astype(str), "actual": val["num_orders"],
        "pred_gradient_boosting": preds["GB (log target)"].round(1),   # log-target model (as before)
        "pred_gb_poisson": preds["GB (Poisson)"].round(1),             # mean-targeting model
        "pred_last_week": preds["Baseline: last week"].round(1),
        "pred_4wk_mean": preds["Baseline: 4-week mean"].round(1),
    })
    out.to_csv(OUT / "forecast_validation.csv", index=False)
    print(f"forecast_validation.csv: {len(out):,} rows (weeks {out.week.min()}-{out.week.max()})")


if __name__ == "__main__":
    export_orders()
    export_forecasts()
    print(f"Saved to {OUT}")
