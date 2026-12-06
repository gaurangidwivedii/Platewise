# PlateWise: Weekly Meal-Demand Forecasting for Kitchen Planning
Poisson gradient boosting cuts MAE ~21% vs. a 4-week-average baseline on 8 held-out weeks, and reduces forecast-implied over-production by ~31% without increasing shortfall.

Kitchens that cook the same amount every week over-produce on slow weeks and run short on busy ones.
PlateWise forecasts next-week orders for every (fulfilment center, meal) pair so production can follow demand.

**Data:** [Food Demand Forecasting](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting) (Kaggle). License/terms: http://opendatacommons.org/licenses/dbcl/1.0/

Weekly orders per fulfilment center and meal, with price, promotion, meal and center attributes.
Download steps: `data/raw/README.md` (raw files are not committed).

## Pipeline
1. **Load and validate** the 3 CSVs into SQLite (`src/db.py`: schema check, indexes, joined view)
2. **SQL analysis**: joins, CASE bucketing, window functions (moving average, RANK) (`sql/queries.sql`)
3. **EDA** with Pandas/Matplotlib/Seaborn (`src/eda.py` -> `reports/figures/`)
4. **Model** 1-week-ahead orders (`src/model.py`): lag features, time-based validation, log-target and Poisson gradient boosting, bias check
5. **Power BI dashboard** (`src/export_powerbi.py` prepares the data): demand overview and promotions & pricing pages built; forecast-accuracy page in progress

## Data summary
456,548 weekly records · 77 fulfilment centers · 51 meals · weeks 1-145 · no missing values.
Orders are heavily right-skewed (mean 262, median 136, max 24,299, skewness 6.9).

![Weekly orders](reports/figures/weekly_total_orders.png)
![Promotion effect](reports/figures/promotion_effect.png)

**Findings**
- **Demand is concentrated in a few categories.** Rice Bowl (~625 orders per center-meal-week) and Sandwich (~530) lead by a wide margin, followed by Salad (~380). Biryani (~30), Pasta (~60) and Desert (~65) sit at the bottom, so category is a strong signal of volume.
- **Cuisine matters too.** Italian averages the most (~360), then Thai (~275) and Indian (~230), with Continental lowest (~165).
- **Promotions go with much higher orders.** Meal-weeks with neither promotion average ~210 orders. With an email promotion or a homepage feature alone it's roughly 430-455, about double. With both it's ~815, close to four times the baseline.
- **Discounts show a threshold.** Discounts under 10% look about the same as no discount (~220), while 10-20% reaches ~345 and 20%+ reaches ~435, roughly double.
- **Center types differ.** TYPE_B has the highest average orders (~320 per center-meal-week) and TYPE_C the lowest (~207), but the distributions overlap heavily, so center type alone doesn't explain demand.

*These are descriptive averages, not causal estimates: promotions and discounts may be applied to meals that were already popular.*

## Run it
```bash
# 1. Download the 3 CSVs into data/raw/ (see data/raw/README.md)
pip install -r requirements.txt
python src/db.py && python src/eda.py && python src/model.py
python src/export_powerbi.py   # optional: CSVs for the Power BI dashboard
```

## Results
Validation: last 8 weeks (138-145), 26,265 rows. Trained on 430,283 rows.
Bias = (sum of predictions - sum of actuals) / sum of actuals.

| Model | RMSLE | MAE | WAPE | Bias |
|---|---|---|---|---|
| Baseline: last week | 0.679 | 79.0 | 34.8% | +1.0% |
| Baseline: 4-week mean | 0.625 | 77.2 | 34.0% | +1.7% |
| Gradient Boosting (log target) | 0.482 | 62.4 | 27.5% | -10.2% |
| Gradient Boosting (Poisson) | 0.493 | 60.7 | 26.7% | -3.7% |

Planning simulation (cook forecast + 10%), forecast-implied over/under-production:

| Model | Over-production | Shortfall |
|---|---|---|
| Baseline: last week | 24.6% | 13.3% |
| Baseline: 4-week mean | 24.4% | 12.3% |
| Gradient Boosting (log target) | 12.9% | 13.9% |
| Gradient Boosting (Poisson) | 16.9% | 10.7% |

The log-target model has the best RMSLE but under-forecasts total demand by ~10%, which flatters its over-production figure and raises its shortfall. The Poisson model targets the mean, so it is much less biased and improves on both baselines for over-production and shortfall.

## Design choices
- **Two loss functions compared:** a log-target model and a Poisson model on raw counts. The log target helps with skew, but back-transforming returns values closer to the median, so totals are under-forecast (see Bias).
- **Time-based split** (last 8 weeks held out), never random.
- **Lags merged on (center, meal, week)**, not shifted by row, because the panel has missing weeks.
- Price, discount and promotion features are assumed **known in advance** for the target week (planned by the business).

## Limitations
- 1-week-ahead only; longer horizons need lags of at least h weeks or a recursive approach.
- The dataset has orders, not leftovers, so **food waste is not measured**. The planning simulation shows forecast-implied over/under-production in orders.
- The preferred model was chosen after seeing results on the same 8-week window, so the reported gains are slightly optimistic. Residual bias is about -3.7%.
- Public dataset from a single company; results may not transfer to other kitchens.

## Next steps
Rolling-origin evaluation over several windows, bias calibration or quantile forecasts, multi-week horizon (the original task forecasts 10 weeks ahead), finishing the forecast-accuracy dashboard page, a Streamlit app for planners.
