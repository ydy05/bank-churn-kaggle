"""Reproduce the final submitted ensemble.

Rank-averages the four selected models with the weights fixed before submission
(weights were chosen on out-of-fold AUC and rounded to a simple 0.30/0.30/0.20/0.20
split, which avoids over-fitting the blend weights to the validation set).

Run:  python src/final_blend.py
Out:  outputs/submission.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import common

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs')

# (model name, weight) — name matches outputs/oof_<name>.npy / outputs/pred_<name>.npy
MODELS = [
    ('lgbte_s4b', 0.30),   # LightGBM + target encoding + S4E1 external rows
    ('cat_s4_5', 0.30),    # CatBoost + S4E1 external rows (5 seeds, 10 folds)
    ('cat_hybrid', 0.20),  # CatBoost + explicit TE features + S4E1 external rows
    ('cat_cpu', 0.20),     # CatBoost, competition data only
]


def main():
    tr, te, ss, y = common.load()
    rank = lambda a: rankdata(a) / len(a)
    oof = np.zeros(len(y))
    pred = np.zeros(len(ss))
    print('%-12s %-8s %s' % ('model', 'weight', 'OOF AUC'))
    for name, w in MODELS:
        o = np.load(os.path.join(OUT, 'oof_%s.npy' % name))
        p = np.load(os.path.join(OUT, 'pred_%s.npy' % name))
        assert len(o) == len(y) and len(p) == len(ss)
        print('%-12s %-8.2f %.5f' % (name, w, roc_auc_score(y, o)))
        oof += w * rank(o)
        pred += w * rank(p)
    print('%-12s %-8s %.5f' % ('BLEND', '1.00', roc_auc_score(y, oof)))
    sub = ss.copy()
    sub['Exited'] = pred
    sub.to_csv(os.path.join(OUT, 'submission.csv'), index=False)
    print('wrote', os.path.join(OUT, 'submission.csv'))


if __name__ == '__main__':
    main()
