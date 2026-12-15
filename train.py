"""Train and compare RUL models on NASA C-MAPSS FD001. Run:  python train.py"""
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rul_utils import *

rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

# ---------- data ----------
train = add_features(load_train())
test_raw, true_rul = load_test()
test = add_features(test_raw)
FEATS = feature_columns(train)
X, y, groups = train[FEATS], train["RUL"], train["unit"]

# Official protocol: evaluate on the LAST recorded cycle of every test engine
test_last = test.groupby("unit").tail(1)
X_test, y_test = test_last[FEATS], true_rul

models = {
    "Ridge (baseline)": make_pipeline(StandardScaler(), Ridge(alpha=10)),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.3, n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, l2_regularization=1.0, random_state=42),
}

# ---------- model selection: GroupKFold by engine (no leakage between cycles of one engine) ----------
gkf = GroupKFold(n_splits=5)
results = {}
for name, m in models.items():
    oof = cross_val_predict(m, X, y, groups=groups, cv=gkf, n_jobs=1)
    results[name] = {"cv_rmse": rmse(y, oof)}
    print(f"{name:20s} CV RMSE: {results[name]['cv_rmse']:.2f}")

# ---------- final fit + held-out test ----------
for name, m in models.items():
    m.fit(X, y)
    pred = np.clip(m.predict(X_test), 0, RUL_CAP)
    results[name].update(
        test_rmse=rmse(y_test, pred),
        test_mae=float(mean_absolute_error(y_test, pred)),
        test_r2=float(r2_score(y_test, pred)),
        nasa_score=nasa_score(y_test, pred),
    )
    print(f"{name:20s} TEST RMSE {results[name]['test_rmse']:.2f} | MAE {results[name]['test_mae']:.2f} | "
          f"R2 {results[name]['test_r2']:.3f} | NASA score {results[name]['nasa_score']:.0f}")

best = min(results, key=lambda k: results[k]["cv_rmse"])  # chosen by CV only, never by test
print("\nBest model (by CV):", best)

# ---------- save artefacts ----------
joblib.dump({"model": models[best], "features": FEATS, "name": best}, "models/best_model.joblib")
json.dump({"best": best, "results": results}, open("models/metrics.json", "w"), indent=2)

# ---------- plots ----------
best_pred = np.clip(models[best].predict(X_test), 0, RUL_CAP)

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(y_test, best_pred, alpha=0.7)
lim = [0, max(y_test.max(), best_pred.max()) + 5]
ax.plot(lim, lim, "r--", label="perfect prediction")
ax.set(xlabel="True RUL (cycles)", ylabel="Predicted RUL (cycles)", title=f"{best}: predicted vs true (100 test engines)")
ax.legend(); fig.tight_layout(); fig.savefig("outputs/pred_vs_true.png", dpi=130); plt.close(fig)

order = np.argsort(y_test)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(np.asarray(y_test)[order], "o-", label="True RUL", ms=3)
ax.plot(best_pred[order], "s-", label="Predicted RUL", ms=3)
ax.set(xlabel="Test engines (sorted by true RUL)", ylabel="RUL (cycles)", title="Prediction vs truth")
ax.legend(); fig.tight_layout(); fig.savefig("outputs/sorted_rul.png", dpi=130); plt.close(fig)

if hasattr(models["Random Forest"], "feature_importances_"):
    imp = models["Random Forest"].feature_importances_
    idx = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(np.array(FEATS)[idx], imp[idx])
    ax.set(title="Top 15 features (Random Forest)")
    fig.tight_layout(); fig.savefig("outputs/feature_importance.png", dpi=130); plt.close(fig)
print("Saved model, metrics and plots.")
