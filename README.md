# PlateWise: Weekly Meal-Demand Forecasting for Kitchen Planning

Kitchens that cook the same amount every week over-produce on slow weeks and run short on busy ones.
PlateWise forecasts next-week orders for every (fulfilment center, meal) pair so production can follow demand.

**Data:** Kaggle *Food Demand Forecasting* dataset (`<<< add dataset link, author and license/terms >>>`).
Weekly orders per fulfilment center and meal, with price, promotion, meal and center attributes.
Download steps: `data/raw/README.md` (raw files are not committed).

## Pipeline
1. **Load and validate** the 3 CSVs into SQLite (`src/db.py`: schema check, indexes, joined view)
2. **SQL analysis**: joins, CASE bucketing, window functions (moving average, RANK) (`sql/queries.sql`)
3. **EDA** with Pandas/Matplotlib/Seaborn (`src/eda.py` -> `reports/figures/`)
4. **Model** 1-week-ahead orders (`src/model.py`): lag features, log target, gradient boosting, time-based validation
5. **Dashboard** in Power BI / Tableau on the SQLite data (screenshot in `reports/`)

## Run it
```bash
pip install -r requirements.txt
python src/db.py && python src/eda.py && python src/model.py
```

## Results  (`<<< fill from your own run >>>`)
| Model | RMSLE | MAE | WAPE |
|---|---|---|---|
| Baseline: last week | | | |
| Baseline: 4-week mean | | | |
| Gradient Boosting | | | |

- EDA insights: `<<< 3-4 findings in your own words: promotions, discounts, cuisine/category, center type >>>`
- Top drivers (permutation importance): `<<< list >>>`
- Planning simulation (cook forecast + 10%): over-production `<<< x% >>>` vs `<<< y% >>>` for the best baseline; shortfall `<<< >>>`

## Design choices
- **Log1p target** because orders are right-skewed; evaluated with RMSLE, MAE and WAPE.
- **Time-based split** (last 8 weeks held out), never random.
- **Lags merged on (center, meal, week)**, not shifted by row, because the panel has missing weeks.
- Price, discount and promotion features are assumed **known in advance** for the target week (planned by the business).

## Limitations
- 1-week-ahead only; longer horizons need lags of at least h weeks or a recursive approach.
- The dataset has orders, not leftovers, so **food waste is not measured**. The planning simulation shows forecast-implied over/under-production in orders.
- Public dataset from a single company; results may not transfer to other kitchens.

## Next steps
Multi-week horizon (the original task forecasts 10 weeks ahead), hyperparameter tuning, prediction intervals, a Streamlit app for planners.
