"""Train a set of candidate models with repeated stratified CV; save OOF + test preds."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import common

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs')
CATS = ['Geography', 'Gender', 'Surname']
SEEDS = [42, 43, 44, 45, 46]


def prep(mode='raw'):
    tr, te, ss, y = common.load()
    a = (common.fe(tr, mode) if mode != 'raw' else tr.copy()).drop(columns=['id', 'Exited'])
    b = (common.fe(te, mode) if mode != 'raw' else te.copy()).drop(columns=['id'])
    for c in CATS:
        if c in a.columns:
            a[c] = a[c].astype(str).astype('category')
            b[c] = b[c].astype(str).astype('category')
    return a, b, y, ss


def run(name, fit, a, b, y, seeds=SEEDS, nfold=5):
    oof = np.zeros(len(y)); pred = np.zeros(len(b)); per = []
    t0 = time.time()
    for s in seeds:
        o = np.zeros(len(y)); p = np.zeros(len(b))
        for tri, vai in StratifiedKFold(nfold, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            m = fit(a.iloc[tri], y[tri], a.iloc[vai], y[vai])
            o[vai] = m.predict_proba(a.iloc[vai])[:, 1]
            p += m.predict_proba(b)[:, 1] / nfold
        oof += o / len(seeds); pred += p / len(seeds); per.append(float(roc_auc_score(y, o)))
    row = dict(model=name, oof=float(roc_auc_score(y, oof)), mean_per=float(np.mean(per)),
               std_per=float(np.std(per)), per=per, secs=round(time.time() - t0, 1),
               ts=time.strftime('%H:%M:%S'))
    np.save(f'{OUT}\\oof_{name}.npy', oof); np.save(f'{OUT}\\pred_{name}.npy', pred)
    with open(f'{OUT}\\final_log.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)
    return oof, pred


# ------------- model factories -------------
def lgb_fit(nl=31, mc=200, lr=0.02, ff=0.65, bf=0.7, l2=1.0):
    import lightgbm as lgb
    def f(xa, ya, xb, yb):
        m = lgb.LGBMClassifier(n_estimators=4000, num_leaves=nl, min_child_samples=mc,
            learning_rate=lr, colsample_bytree=ff, subsample=bf, subsample_freq=1,
            reg_lambda=l2, verbose=-1, n_jobs=8, random_state=42)
        m.fit(xa, ya, eval_set=[(xb, yb)], eval_metric='auc',
              callbacks=[lgb.early_stopping(200, verbose=False)])
        return m
    return f


def cat_fit(depth=6, l2=3.0, lr=0.06, iters=1500, gpu=True):
    from catboost import CatBoostClassifier
    def f(xa, ya, xb, yb):
        m = CatBoostClassifier(iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2,
            loss_function='Logloss', eval_metric='Logloss', random_seed=42, thread_count=8,
            verbose=False, allow_writing_files=False, early_stopping_rounds=150,
            task_type='GPU' if gpu else 'CPU', devices='0' if gpu else None,
            cat_features=[c for c in CATS if c in xa.columns])
        m.fit(xa, ya, eval_set=(xb, yb))
        return m
    return f


def rf_fit(n=800, leaf=5):
    from sklearn.ensemble import RandomForestClassifier
    def f(xa, ya, xb, yb):
        m = RandomForestClassifier(n_estimators=n, min_samples_leaf=leaf, max_features='sqrt',
            n_jobs=8, random_state=42)
        m.fit(xa, ya)
        return m
    return f


def xgb_fit(depth=6, mcw=5, lr=0.02, ff=0.8, bf=0.8, l2=1.0):
    from xgboost import XGBClassifier
    def f(xa, ya, xb, yb):
        m = XGBClassifier(n_estimators=4000, learning_rate=lr, max_depth=depth,
            min_child_weight=mcw, subsample=bf, colsample_bytree=ff, reg_lambda=l2,
            tree_method='hist', enable_categorical=True, max_cat_to_onehot=1,
            eval_metric='auc', early_stopping_rounds=200, n_jobs=8, random_state=42, verbosity=0)
        m.fit(xa, ya, eval_set=[(xb, yb)], verbose=False)
        return m
    return f


REGISTRY = {
    'lgb_best': lambda: lgb_fit(31, 200, 0.02, 0.65, 0.7, 1.0),
    'lgb_t2': lambda: lgb_fit(31, 20, 0.03, 0.5, 0.7, 50.0),
    'lgb_alt': lambda: lgb_fit(7, 40, 0.015, 0.5, 1.0, 50.0),
    'cat6': lambda: cat_fit(6, 3.0, 0.06, 1500, True),
    'cat8': lambda: cat_fit(8, 6.0, 0.06, 1500, True),
    'cat_cpu': lambda: cat_fit(6, 3.0, 0.06, 2000, False),
    'rf': lambda: rf_fit(800, 5),
    'xgb': lambda: xgb_fit(),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    args = ap.parse_args()
    a, b, y, ss = prep('raw')
    seeds = SEEDS[:args.seeds]
    for nm in args.models:
        run(nm, REGISTRY[nm](), a, b, y, seeds=seeds, nfold=args.folds)


if __name__ == '__main__':
    main()
