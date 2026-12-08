"""LightGBM / XGBoost with leak-free out-of-fold target encoding of categoricals.

CatBoost's ordered target statistics turn out to be worth ~+0.005 AUC here, so we
replicate that signal explicitly: each categorical gets a smoothed target mean
encoded with an inner CV on the training fold only.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import common
import lightgbm as lgb

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs')
CATS = ['Geography', 'Gender', 'Surname']
NUM = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
       'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
TE_COLS = ['Surname', 'Geography', 'Gender', 'CustomerId',
           'GeoGen', 'Surn_Geo', 'Surn_Gen', 'AgeBin', 'Cust_Surn']
SEEDS = [42, 43, 44]


def base_frame(df):
    x = df.copy()
    x['GeoGen'] = x['Geography'].astype(str) + '_' + x['Gender'].astype(str)
    x['Surn_Geo'] = x['Surname'].astype(str) + '_' + x['Geography'].astype(str)
    x['Surn_Gen'] = x['Surname'].astype(str) + '_' + x['Gender'].astype(str)
    x['AgeBin'] = pd.cut(x['Age'], [0, 25, 30, 35, 40, 45, 50, 55, 60, 120], labels=False).astype(str)
    x['Cust_Surn'] = x['CustomerId'].astype(str) + '_' + x['Surname'].astype(str)
    x['ZeroBalance'] = (x['Balance'] == 0).astype(int)
    return x


def te_fit_stats(src, y, col, k=20.0):
    g = pd.DataFrame({col: src[col].astype(str).values, 'y': y}).groupby(col)['y'].agg(['sum', 'count'])
    prior = float(y.mean())
    return (g['sum'] + k * prior) / (g['count'] + k), prior


def add_te(train_df, y_tr, other_df, cols, k=20.0, inner=5, seed=7):
    """OOF target encoding for train_df (inner CV) and full-fold stats for others."""
    tr = train_df.copy()
    oof_vals = {c: np.full(len(tr), np.nan) for c in cols}
    for itr, iva in StratifiedKFold(inner, shuffle=True, random_state=seed).split(tr, y_tr):
        for c in cols:
            enc, prior = te_fit_stats(tr.iloc[itr], y_tr[itr], c, k)
            oof_vals[c][iva] = tr.iloc[iva][c].astype(str).map(enc).fillna(prior).values
    for c in cols:
        tr['te_' + c] = oof_vals[c]
    outs = []
    for od in other_df if isinstance(other_df, (list, tuple)) else [other_df]:
        o = od.copy()
        for c in cols:
            enc, prior = te_fit_stats(train_df, y_tr, c, k)
            o['te_' + c] = o[c].astype(str).map(enc).fillna(prior).values
        outs.append(o)
    return tr, outs


def run(name, fit, train_df, y, test_df, k=20.0, seeds=SEEDS, nfold=5):
    oof = np.zeros(len(y)); pred = np.zeros(len(test_df)); per = []
    t0 = time.time()
    for s in seeds:
        o = np.zeros(len(y)); p = np.zeros(len(test_df))
        for tri, vai in StratifiedKFold(nfold, shuffle=True, random_state=s).split(np.zeros(len(y)), y):
            tr = train_df.iloc[tri].reset_index(drop=True)
            va = train_df.iloc[vai].reset_index(drop=True)
            ytr = y[tri]
            tr2, (va2, te2) = add_te(tr, ytr, [va, test_df], TE_COLS, k=k)
            drop = CATS + ['CustomerId'] + TE_COLS
            m = fit(tr2.drop(columns=[c for c in drop if c in tr2.columns]),
                    ytr, va2.drop(columns=[c for c in drop if c in va2.columns]), y[vai])
            o[vai] = m.predict_proba(va2.drop(columns=[c for c in drop if c in va2.columns]))[:, 1]
            p += m.predict_proba(te2.drop(columns=[c for c in drop if c in te2.columns]))[:, 1] / nfold
        oof += o / len(seeds); pred += p / len(seeds); per.append(float(roc_auc_score(y, o)))
    row = dict(model=name, oof=float(roc_auc_score(y, oof)), mean_per=float(np.mean(per)),
               std_per=float(np.std(per)), per=per, k=k, secs=round(time.time() - t0, 1))
    np.save(f'{OUT}\\oof_{name}.npy', oof); np.save(f'{OUT}\\pred_{name}.npy', pred)
    with open(f'{OUT}\\te_log.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def lgb_fit(nl=31, mc=200, lr=0.02, ff=0.65, bf=0.7, l2=1.0):
    def f(xa, ya, xb, yb):
        m = lgb.LGBMClassifier(n_estimators=4000, num_leaves=nl, min_child_samples=mc,
            learning_rate=lr, colsample_bytree=ff, subsample=bf, subsample_freq=1,
            reg_lambda=l2, verbose=-1, n_jobs=8, random_state=42)
        m.fit(xa, ya, eval_set=[(xb, yb)], eval_metric='auc',
              callbacks=[lgb.early_stopping(200, verbose=False)])
        return m
    return f


def main():
    tr, te, ss, y = common.load()
    train_df = base_frame(tr.drop(columns=['id', 'Exited']))
    test_df = base_frame(te.drop(columns=['id']))
    which = sys.argv[1] if len(sys.argv) > 1 else 'lgb'
    if which == 'lgb':
        for k in [5.0, 20.0, 60.0]:
            run(f'lgbte_k{int(k)}', lgb_fit(), train_df, y, test_df, k=k)
    elif which == 'lgb2':
        run('lgbte_alt', lgb_fit(7, 40, 0.015, 0.5, 1.0, 50.0), train_df, y, test_df, k=20.0)


if __name__ == '__main__':
    main()
