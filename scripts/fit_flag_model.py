"""Fit the review-score model on DEV predictions (run outputs/flags.py-style dump first: see docs).
    python scripts/fit_flag_model.py flags_dev.json checkpoints/lr_snap/flag_model.pkl
Reports page-grouped 5-fold CV quality and sets colour thresholds: red = riskiest 10%, amber = next 10% (by CV risk)."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.flagmodel import features

d = json.load(open(sys.argv[1]))["cells"]
for c in d:
    c["confidence"], c["residual"], c["index"] = c["conf"], c["res"], c["idx"]; c["slot_conf"] = c["sc"]
X = np.array([features(c) for c in d]); y = np.array([1 - c["ok"] for c in d]); g = np.array([c["page"] for c in d])
mk = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, random_state=42)
oof = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, y, g):
    oof[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
print("CV AUC raw conf %.3f -> learned %.3f" % (roc_auc_score(y, -X[:, 0]), roc_auc_score(y, oof)))
q10, q20 = np.quantile(oof, 0.90), np.quantile(oof, 0.80)
for name, t in (("red", q10), ("red+amber", q20)):
    fl = oof >= t
    print("%s: flags %.1f%% of cells, catches %.1f%% of wrong cells" % (name, 100 * fl.mean(), 100 * (fl & (y == 1)).sum() / y.sum()))
Path(sys.argv[2]).write_bytes(pickle.dumps(dict(model=mk().fit(X, y), conf_high=float(1 - q20), conf_medium=float(1 - q10))))
print("thresholds: high >= %.3f, medium >= %.3f" % (1 - q20, 1 - q10))
