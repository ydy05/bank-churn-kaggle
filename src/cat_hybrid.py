"""CatBoost with explicit target-encoding features + S4E1 external rows (hybrid).

Different inductive bias from both cat_s4 (pure native CTR) and lgbte_s4 (LightGBM),
so it is a candidate diversity source for the blend.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import common
from te_model import base_frame, te_fit_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S4 = os.path.join(ROOT, 'data', 's4e1', 'train.csv')
OUT = os.path.join(ROOT, 'outputs')
TE_COLS = ['Surname', 'Geography', 'Gender', 'GeoGen', 'Surn_Geo']
CATS = ['Geography', 'Gender', 'Surname']


def nonfeat(df):
    return [c for c in df.columns if str(df[c].dtype) in ('object', 'category')]


def add_te(train_df, y_tr, targets, k=20.0, inner=5, seed=7):
    tr = train_df.copy(); vals = {c: np.full(len(tr), np.nan) for c in TE_COLS}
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
    tr, te, ss, y = common.load()
    a = base_frame(tr.drop(columns=['id', 'Exited']))
    b = base_frame(te.drop(columns=['id']))
    s = pd.read_csv(S4).drop(columns=['id'])
    s_frame = base_frame(s.drop(columns=['Exited']))
    sy = s['Exited'].astype(int).values
    w_s4 = 0.15
    oof = np.zeros(len(y)); pred = np.zeros(len(b)); per = []
    t0 = time.time()
    for sd in [42, 43]:
        o = np.zeros(len(y)); p = np.zeros(len(b))
        for tri, vai in StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(len(y)), y):
            trf = a.iloc[tri].reset_index(drop=True); vaf = a.iloc[vai].reset_index(drop=True)
            tr2, (va2, te2) = add_te(trf, y[tri], [vaf, b])
            s2 = s_frame.copy()
            for c in TE_COLS:
                enc, prior = te_fit_stats(trf, y[tri], c, 20.0)
                s2['te_' + c] = s2[c].astype(str).map(enc).fillna(prior).values
            extra = [c for c in tr2.columns if str(tr2[c].dtype) in ('object','category') and c not in CATS]
            tr2 = tr2.drop(columns=extra); s2 = s2.drop(columns=extra)
            va2 = va2.drop(columns=extra); te2 = te2.drop(columns=extra)
            Xa = pd.concat([tr2, s2], axis=0, ignore_index=True)
            ya = np.concatenate([y[tri], sy])
            wt = np.concatenate([np.ones(len(tri)), np.full(len(s2), w_s4)])
            m = CatBoostClassifier(iterations=1200, learning_rate=0.06, depth=6, l2_leaf_reg=3.0,
                loss_function='Logloss', eval_metric='Logloss', random_seed=42, thread_count=8,
                verbose=False, allow_writing_files=False, early_stopping_rounds=150,
                task_type='GPU', devices='0', cat_features=CATS)
            m.fit(Xa, ya, sample_weight=wt, eval_set=(va2, y[vai]))
            o[vai] = m.predict_proba(va2)[:, 1]
            p += m.predict_proba(te2)[:, 1] / 5
        per.append(float(roc_auc_score(y, o))); oof += o / 2; pred += p / 2
        print(json.dumps(dict(seed=sd, auc=per[-1], secs=round(time.time() - t0, 1))), flush=True)
    row = dict(model='cat_hybrid', oof=float(roc_auc_score(y, oof)), mean_per=float(np.mean(per)),
               per=per, secs=round(time.time() - t0, 1))
    np.save(f'{OUT}\\oof_cat_hybrid.npy', oof); np.save(f'{OUT}\\pred_cat_hybrid.npy', pred)
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
