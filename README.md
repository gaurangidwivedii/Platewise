# PlateWise: Weekly Meal-Demand Forecasting for Kitchen Planning
Gradient boosting cuts MAE ~19% vs. a 4-week-average baseline on 8 held-out weeks and roughly halves forecast-implied over-production.

Kitchens that cook the same amount every week over-produce on slow weeks and run short on busy ones.
PlateWise forecasts next-week orders for every (fulfilment center, meal) pair so production can follow demand.

**Data:** [Food Demand Forecasting](https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting) (Kaggle). License/terms: http://opendatacommons.org/licenses/dbcl/1.0/

Weekly orders per fulfilment center and meal, with price, promotion, meal and center attributes.
Download steps: `data/raw/README.md` (raw files are not committed).

## Pipeline
1. **Load and validate** the 3 CSVs into SQLite (`src/db.py`: schema check, indexes, joined view)
2. **SQL analysis**: joins, CASE bucketing, window functions (moving average, RANK) (`sql/queries.sql`)
3. **EDA** with Pandas/Matplotlib/Seaborn (`src/eda.py` -> `reports/figures/`)
4. **Model** 1-week-ahead orders (`src/model.py`): lag features, log target, gradient boosting, time-based validation
5. **Dashboard** (Power BI): *planned*

## Data summary
456,548 weekly records · 77 fulfilment centers · 51 meals · weeks 1-145 · no missing values.
Orders are heavily right-skewed (mean 262, median 136, max 24,299, skewness 6.9), so the model predicts log(1 + orders).

![Weekly orders](reports/figures/weekly_total_orders.png)
![Promotion effect](reports/figures/promotion_effect.png)

**Findings**
- **Demand is concentrated in a few categories.** Rice Bowl (~625 orders per center-meal-week) and Sandwich (~530) lead by a wide margin, followed by Salad (~380). Biryani (~30), Pasta (~60) and Desert (~65) sit at the bottom, so category is a strong signal of volume.
- **Cuisine matters too.** Italian averages the most (~360), then Thai (~275) and Indian (~230), with Continental lowest (~165).
- **Promotions go with much higher orders.** Meal-weeks with neither promotion average ~210 orders. With an email promotion or a homepage feature alone it's roughly 430-455, about double. With both it's ~815, close to four times the baseline.
- **Discounts show a threshold.** Discounts under 10% look about the same as no discount (~220), while 10-20% reaches ~345 and 20%+ reaches ~435, roughly double.
- **Center type differences are modest.** TYPE_B has the highest median log-orders and TYPE_C the lowest, but the distributions overlap heavily, so the center type alone says little.

*These are descriptive averages, not causal estimates: promotions and discounts may be applied to meals that were already popular.*

## Run it
```bash
# 1. Download the 3 CSVs into data/raw/ (see data/raw/README.md)
pip install -r requirements.txt
python src/db.py && python src/eda.py && python src/model.py
```

## Results
Validation: last 8 weeks (138-145), 26,265 rows. Trained on 430,283 rows.

| Model | RMSLE | MAE | WAPE |
|---|---|---|---|
| Baseline: last week | 0.679 | 79.0 | 34.8% |
| Baseline: 4-week mean | 0.625 | 77.2 | 34.0% |
| Gradient Boosting | 0.482 | 62.4 | 27.5% |

Planning simulation (cook forecast + 10%), forecast-implied over/under-production:

| Model | Over-production | Shortfall |
|---|---|---|
| Baseline: last week | 24.6% | 13.3% |
| Baseline: 4-week mean | 24.4% | 12.3% |
| Gradient Boosting | 12.9% | 13.9% |

The model roughly halves over-production but does not reduce shortfall.
A flat 10% buffer is a crude policy; quantile forecasts are a next step.  

## Design choices
- **Log1p target** because orders are right-skewed; evaluated with RMSLE, MAE and WAPE.
- **Time-based split** (last 8 weeks held out), never random.
- **Lags merged on (center, meal, week)**, not shifted by row, because the panel has missing weeks.
- Price, discount and promotion features are assumed **known in advance** for the target week (planned by the business).

## Limitations
- 1-week-ahead only; longer horizons need lags of at least h weeks or a recursive approach.
- The dataset has orders, not leftovers, so **food waste is not measured**. The planning simulation shows forecast-implied over/under-production in orders.
- Public dataset from a single company; results may not transfer to other kitchens.
- Evaluated on a single 8-week validation window; a rolling-origin evaluation would give a more reliable estimate.
  
## Next steps
Multi-week horizon (the original task forecasts 10 weeks ahead), hyperparameter tuning, prediction intervals, a Streamlit app for planners.
