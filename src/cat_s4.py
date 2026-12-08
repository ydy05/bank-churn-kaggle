"""CatBoost trained on our data + Playground S4E1 external rows (GPU).

The external rows add ~11x more data from the same synthetic generator family;
they are weighted down so our own rows still dominate. Validation is always a
fold of OUR data, so no external label leaks into the score.
"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import common

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S4 = os.path.join(ROOT, 'data', 's4e1', 'train.csv')
OUT = os.path.join(ROOT, 'outputs')
CATS = ['Geography', 'Gender', 'Surname']
FEATS = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance',
         'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Surname']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--weight', type=float, default=0.1)
    ap.add_argument('--iters', type=int, default=1200)
    ap.add_argument('--tag', default='cat_s4')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--seed_list', default='')
    ap.add_argument('--boosting', default='')
    args = ap.parse_args()
    tr, te, ss, y = common.load()
    s = pd.read_csv(S4)
    allx = pd.concat([tr[FEATS], te[FEATS], s[FEATS]], axis=0, ignore_index=True)
    for c in CATS:
        allx[c] = allx[c].astype(str).astype('category')
    n1, n2 = len(tr), len(te)
    a = allx.iloc[:n1]; b = allx.iloc[n1:n1 + n2]; sx = allx.iloc[n1 + n2:]
    sy = s['Exited'].astype(int).values
    seeds = [int(x) for x in args.seed_list.split(',')] if args.seed_list else [42, 43, 44][:args.seeds]
    oof = np.zeros(len(y)); pred = np.zeros(len(b)); per = []
    t0 = time.time()
    for sd in seeds:
        o = np.zeros(len(y)); p = np.zeros(len(b))
        for tri, vai in StratifiedKFold(args.folds, shuffle=True, random_state=sd).split(np.zeros(len(y)), y):
            xa = pd.concat([a.iloc[tri], sx], axis=0, ignore_index=True)
            ya = np.concatenate([y[tri], sy])
            w = np.concatenate([np.ones(len(tri)), np.full(len(sx), args.weight)])
            m = CatBoostClassifier(iterations=args.iters, learning_rate=0.06, depth=6, l2_leaf_reg=3.0,
                loss_function='Logloss', eval_metric='Logloss', random_seed=42, thread_count=8,
                verbose=False, allow_writing_files=False, early_stopping_rounds=150,
                task_type='GPU' if args.gpu else 'CPU', devices='0' if args.gpu else None,
                boosting_type=args.boosting if args.boosting else 'Plain',
                cat_features=CATS)
            m.fit(xa, ya, sample_weight=w, eval_set=(a.iloc[vai], y[vai]))
            o[vai] = m.predict_proba(a.iloc[vai])[:, 1]
            p += m.predict_proba(b)[:, 1] / args.folds
        per.append(float(roc_auc_score(y, o)))
        oof += o / len(seeds); pred += p / len(seeds)
        print(json.dumps(dict(seed=sd, auc=per[-1], secs=round(time.time() - t0, 1))), flush=True)
    row = dict(model=args.tag, oof=float(roc_auc_score(y, oof)), mean_per=float(np.mean(per)),
               std_per=float(np.std(per)), per=per, weight=args.weight, folds=args.folds,
               secs=round(time.time() - t0, 1))
    np.save(f'{OUT}\\oof_{args.tag}.npy', oof); np.save(f'{OUT}\\pred_{args.tag}.npy', pred)
    with open(f'{OUT}\\final_log.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
