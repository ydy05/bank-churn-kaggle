"""Final LightGBM + target encoding + Playground S4E1 external rows.

Produces outputs/oof_lgbte_s4.npy and outputs/pred_lgbte_s4.npy (10-fold,
multiple seeds). TE statistics always come from the current fold's own training
rows only, so validation labels never leak into the features.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import common
from te_model import base_frame, te_fit_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S4 = os.path.join(ROOT, 'data', 's4e1', 'train.csv')
OUT = os.path.join(ROOT, 'outputs')
TE_COLS = ['Surname', 'Geography', 'Gender', 'GeoGen', 'Surn_Geo', 'Surn_Gen']
SEEDS = [42, 43, 44, 45, 46]


def nonfeat(df):
    return [c for c in df.columns if str(df[c].dtype) in ('object', 'category')]


def add_te(train_df, y_tr, targets, k=20.0, inner=5, seed=7):
    tr = train_df.copy()
    vals = {c: np.full(len(tr), np.nan) for c in TE_COLS}
    for itr, iva in StratifiedKFold(inner, shuffle=True, random_state=seed).split(tr, y_tr):
        for c in TE_COLS:
            enc, prior = te_fit_stats(tr.iloc[itr], y_tr[itr], c, k)
            vals[c][iva] = tr.iloc[iva][c].astype(str).map(enc).fillna(prior).values
    for c in TE_COLS:
        tr['te_' + c] = vals[c]
    out = []
    for od in targets:
        o = od.copy()
        for c in TE_COLS:
            enc, prior = te_fit_stats(train_df, y_tr, c, k)
            o['te_' + c] = o[c].astype(str).map(enc).fillna(prior).values
        out.append(o)
    return tr, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--weight', type=float, default=0.1)
    ap.add_argument('--tag', default='lgbte_s4')
    args = ap.parse_args()
    tr, te, ss, y = common.load()
    a = base_frame(tr.drop(columns=['id', 'Exited']))
    b = base_frame(te.drop(columns=['id']))
    s = pd.read_csv(S4).drop(columns=['id'])
    s_frame = base_frame(s.drop(columns=['Exited']))
    sy = s['Exited'].astype(int).values
    seeds = SEEDS[:args.seeds]
    oof = np.zeros(len(y)); pred = np.zeros(len(b)); per = []
    t0 = time.time()
    for seed in seeds:
        o = np.zeros(len(y)); p = np.zeros(len(b))
        for tri, vai in StratifiedKFold(args.folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
            trf = a.iloc[tri].reset_index(drop=True); vaf = a.iloc[vai].reset_index(drop=True)
            tr2, (va2, te2) = add_te(trf, y[tri], [vaf, b], k=20.0)
            # external rows share the fold's TE mapping
            s2 = s_frame.copy()
            for c in TE_COLS:
                enc, prior = te_fit_stats(trf, y[tri], c, 20.0)
                s2['te_' + c] = s2[c].astype(str).map(enc).fillna(prior).values
            drop = nonfeat(tr2)
            Xa = tr2.drop(columns=drop)
            Xa = pd.concat([Xa, s2.drop(columns=nonfeat(s2))], axis=0, ignore_index=True)
            ya = np.concatenate([y[tri], sy])
            w = np.concatenate([np.ones(len(tri)), np.full(len(s2), args.weight)])
            Xv = va2.drop(columns=drop); Xt = te2.drop(columns=drop)
            m = lgb.LGBMClassifier(n_estimators=4000, num_leaves=31, min_child_samples=200,
                learning_rate=0.02, colsample_bytree=0.65, subsample=0.7, subsample_freq=1,
                reg_lambda=1.0, verbose=-1, n_jobs=8, random_state=42)
            m.fit(Xa, ya, sample_weight=w, eval_set=[(Xv, y[vai])], eval_metric='auc',
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            o[vai] = m.predict_proba(Xv)[:, 1]
            p += m.predict_proba(Xt)[:, 1] / args.folds
        per.append(float(roc_auc_score(y, o)))
        oof += o / len(seeds); pred += p / len(seeds)
        print(json.dumps(dict(seed=seed, auc=per[-1], secs=round(time.time() - t0, 1))), flush=True)
    row = dict(model=args.tag, oof=float(roc_auc_score(y, oof)), mean_per=float(np.mean(per)),
               std_per=float(np.std(per)), per=per, weight=args.weight,
               folds=args.folds, secs=round(time.time() - t0, 1))
    np.save(f'{OUT}\\oof_{args.tag}.npy', oof); np.save(f'{OUT}\\pred_{args.tag}.npy', pred)
    with open(f'{OUT}\\final_log.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
