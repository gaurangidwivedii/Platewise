"""1-week-ahead demand forecasting per (center, meal).

Setup (be able to explain this in an interview):
  * Target: log1p(num_orders) -> predictions mapped back with expm1.
  * Features known in advance for the target week: price, base price, discount,
    promotions, center/meal attributes, week-of-year.
  * Demand history: orders 1-4 weeks earlier, merged by (center, meal, week) so missing
    weeks don't misalign lags (the panel has gaps). Missing lags are left as NaN.
  * Time-based split: train on early weeks, validate on the last VAL_WEEKS weeks.
  * Baselines: last week's orders; mean of last 4 weeks.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from db import query

VAL_WEEKS = 8
BUFFER = 0.10  # planning simulation: cook forecast + 10%
LAGS = (1, 2, 3, 4)
CATS = ["center_id", "meal_id", "category", "cuisine", "center_type"]
FEATURES = ["checkout_price", "base_price", "discount_pct", "emailer_for_promotion", "homepage_featured",
            "city_code", "region_code", "op_area", "week_of_year",
            *[f"lag_{L}" for L in LAGS], "lag_mean_4", *CATS]


def build_features():
    df = query("SELECT * FROM orders_enriched").sort_values(["center_id", "meal_id", "week"])
    key = ["center_id", "meal_id", "week"]
    base = df[key + ["num_orders"]]
    for L in LAGS:
        s = base.copy(); s["week"] = s["week"] + L
        df = df.merge(s.rename(columns={"num_orders": f"lag_{L}"}), on=key, how="left")
    df["lag_mean_4"] = df[[f"lag_{L}" for L in LAGS]].mean(axis=1)
    df["week_of_year"] = (df["week"] - 1) % 52 + 1
    for c in CATS:
        df[c] = df[c].astype("category")
    return df


def metrics(y, p):
    p = np.clip(p, 0, None)
    return dict(RMSLE=float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))),
                MAE=float(np.mean(np.abs(p - y))),
                WAPE=float(np.abs(p - y).sum() / y.sum()))


def planning_sim(name, y, pred):
    plan = np.ceil(np.clip(pred, 0, None) * (1 + BUFFER))
    over = np.clip(plan - y, 0, None).sum() / y.sum()
    short = np.clip(y - plan, 0, None).sum() / y.sum()
    return dict(model=name, over_production_pct=100 * over, shortfall_pct=100 * short)


def main():
    df = build_features()
    cutoff = df["week"].max() - VAL_WEEKS
    train, val = df[df["week"] <= cutoff], df[df["week"] > cutoff].copy()
    print(f"Train: {len(train):,} rows (weeks <= {cutoff}) | Validation: {len(val):,} rows "
          f"(weeks {cutoff + 1}-{df['week'].max()})\n")
    y = val["num_orders"].to_numpy(float)

    fallback = train["num_orders"].median()
    preds = {
        "Baseline: last week": val["lag_1"].fillna(val["lag_mean_4"]).fillna(fallback).to_numpy(float),
        "Baseline: 4-week mean": val["lag_mean_4"].fillna(fallback).to_numpy(float),
    }
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, categorical_features="from_dtype",
                                          random_state=42)
    model.fit(train[FEATURES], np.log1p(train["num_orders"]))
    preds["Gradient Boosting"] = np.expm1(model.predict(val[FEATURES]))

    rows = {name: metrics(y, p) for name, p in preds.items()}
    print(pd.DataFrame(rows).T.round(3).to_string(), "\n")

    sample = val.sample(min(10_000, len(val)), random_state=0)
    imp = permutation_importance(model, sample[FEATURES], np.log1p(sample["num_orders"]),
                                 n_repeats=3, random_state=0, scoring="neg_mean_squared_error")
    print("Permutation importance (higher = more important):")
    print(pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False).head(8).round(4).to_string())

    print(f"\nPlanning simulation (cook forecast + {BUFFER:.0%}) on validation weeks:")
    print(pd.DataFrame([planning_sim(n, y, p) for n, p in preds.items()]).round(1).to_string(index=False))
    print("NOTE: this is forecast-implied over/under-production in orders, NOT measured food waste.")


if __name__ == "__main__":
    main()
