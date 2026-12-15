# Predictive Maintenance: Remaining Useful Life (RUL) Prediction for Turbofan Engines

Predicts how many operating cycles a jet engine has left before failure using sensor data from the
**NASA C-MAPSS (FD001)** dataset, with an interactive **Streamlit** dashboard for monitoring engine health.

## Problem
Unplanned failures are expensive. If we can estimate each machine's Remaining Useful Life from its sensor
readings, maintenance can be scheduled *before* failure without replacing healthy parts too early.

## Approach
1. **Data**: 100 training engines run to failure, 100 test engines cut off before failure (21 sensors + 3 operating settings).
2. **Target**: RUL per cycle, capped at 125 (early in life degradation is not measurable, a standard practice in the literature).
3. **Cleaning**: dropped 7 constant/uninformative channels.
4. **Feature engineering**: per-engine rolling mean and std (windows 5 and 15) of every sensor to smooth noise and capture degradation trends.
5. **Models**: Ridge (baseline), Random Forest, Gradient Boosting.
6. **Validation**: 5-fold cross-validation **grouped by engine** (prevents leakage between cycles of the same engine). Best model chosen by CV only.
7. **Testing**: official protocol, prediction at the last recorded cycle of each of the 100 test engines.
8. **Dashboard**: per-engine RUL curve, live-monitoring slider, sensor trends, fleet health overview (Healthy / Warning / Critical).

## Results (FD001 test set)
| Model | CV RMSE | Test RMSE | Test MAE | Test R² | NASA score |
|---|---|---|---|---|---|
| Ridge (baseline) | 19.62 | 19.85 | 15.95 | 0.772 | 848 |
| Random Forest | 18.39 | 19.69 | 14.36 | 0.776 | 1283 |
| **Gradient Boosting** | **18.01** | **18.68** | **14.01** | **0.798** | 859 |

RMSE and MAE are in cycles. Gradient Boosting was selected on CV and gives the best test RMSE/MAE/R².

## Run it
```bash
pip install -r requirements.txt
# data/ already contains train_FD001.txt, test_FD001.txt, RUL_FD001.txt
python train.py          # trains, evaluates, saves model + plots
streamlit run app.py     # launches the dashboard
```

## Project structure
```
rul_utils.py   data loading, feature engineering, NASA score
train.py       model comparison, evaluation, plots
app.py         Streamlit dashboard
models/        saved model + metrics.json
outputs/       result plots
data/          C-MAPSS FD001 files
```

## Limitations and next steps
- Tree models treat each cycle independently; sequence models (LSTM/1D-CNN/Transformer) typically reach RMSE ~13-16 on FD001.
- Only the FD001 subset (single operating condition, single fault mode) is used; FD002-FD004 are harder.
- Add prediction intervals (quantile regression) so maintenance decisions can account for uncertainty.

## Data source
A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.
