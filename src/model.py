"""1-week-ahead demand forecasting per (center, meal).

Setup (be able to explain this in an interview):
  * Features known in advance for the target week: price, base price, discount,
    promotions, center/meal attributes, week-of-year.
  * Demand history: orders 1-4 weeks earlier, merged by (center, meal, week) so missing
    weeks don't misalign lags (the panel has gaps). Missing lags are left as NaN.
  * Time-based split: train on early weeks, validate on the last VAL_WEEKS weeks.
  * Baselines: last week's orders; mean of last 4 weeks.
  * Two gradient-boosting variants:
      - log target: trained on log1p(orders). Good on relative error, but predictions
        back-transformed with expm1 trend toward the MEDIAN, so totals are under-forecast.
      - Poisson loss: trained on raw orders, targets the MEAN, so totals are not biased low.
  * Bias = (sum(pred) - sum(actual)) / sum(actual). Always check it: a model can look good
    on per-row error and still under-forecast total demand.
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


def split(df):
    cutoff = df["week"].max() - VAL_WEEKS
    return df[df["week"] <= cutoff], df[df["week"] > cutoff].copy(), cutoff


def _gb(**kw):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                         categorical_features="from_dtype", random_state=42, **kw)


def fit_models(train):
    log_m = _gb().fit(train[FEATURES], np.log1p(train["num_orders"]))
    poi_m = _gb(loss="poisson").fit(train[FEATURES], train["num_orders"])
    return log_m, poi_m


def predict_all(train, val, log_m, poi_m):
    fb = train["num_orders"].median()
    return {
        "Baseline: last week": val["lag_1"].fillna(val["lag_mean_4"]).fillna(fb).to_numpy(float),
        "Baseline: 4-week mean": val["lag_mean_4"].fillna(fb).to_numpy(float),
        "GB (log target)": np.clip(np.expm1(log_m.predict(val[FEATURES])), 0, None),
        "GB (Poisson)": np.clip(poi_m.predict(val[FEATURES]), 0, None),
    }


def metrics(y, p):
    p = np.clip(p, 0, None)
    return dict(RMSLE=float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))),
                MAE=float(np.mean(np.abs(p - y))),
                WAPE=float(np.abs(p - y).sum() / y.sum()),
                Bias=float((p.sum() - y.sum()) / y.sum()))


def planning_sim(name, y, pred):
    plan = np.ceil(np.clip(pred, 0, None) * (1 + BUFFER))
    return dict(model=name,
                over_production_pct=100 * np.clip(plan - y, 0, None).sum() / y.sum(),
                shortfall_pct=100 * np.clip(y - plan, 0, None).sum() / y.sum())


def main():
    df = build_features()
    train, val, cutoff = split(df)
    print(f"Train: {len(train):,} rows (weeks <= {cutoff}) | Validation: {len(val):,} rows "
          f"(weeks {cutoff + 1}-{df['week'].max()})\n")
    y = val["num_orders"].to_numpy(float)

    log_m, poi_m = fit_models(train)
    preds = predict_all(train, val, log_m, poi_m)

    res = pd.DataFrame({n: metrics(y, p) for n, p in preds.items()}).T
    print(res.round(3).to_string(), "\n")
    print("Bias = (sum(pred) - sum(actual)) / sum(actual); near 0 is what you want.\n")

    best = res.loc[["GB (log target)", "GB (Poisson)"], "MAE"].idxmin()
    model, tf = (log_m, np.log1p) if best == "GB (log target)" else (poi_m, lambda v: v)
    sample = val.sample(min(10_000, len(val)), random_state=0)
    imp = permutation_importance(model, sample[FEATURES], tf(sample["num_orders"]), n_repeats=3,
                                 random_state=0, scoring="neg_mean_absolute_error")
    print(f"Permutation importance for {best} (lower MAE of the two GB models):")
    print(pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False).head(8).round(4).to_string())

    print(f"\nPlanning simulation (cook forecast + {BUFFER:.0%}) on validation weeks:")
    print(pd.DataFrame([planning_sim(n, y, p) for n, p in preds.items()]).round(1).to_string(index=False))
    print("NOTE: forecast-implied over/under-production in orders, NOT measured food waste.")


if __name__ == "__main__":
    main()
