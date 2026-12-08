"""Structural checks for the Kaggle submission file."""
import os

import numpy as np
import pandas as pd

import common

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs')


def main():
    tr, te, ss, y = common.load()
    sub = pd.read_csv(os.path.join(OUT, 'submission.csv'))
    assert list(sub.columns) == ['id', 'Exited'], sub.columns
    assert len(sub) == len(ss) == 10000
    assert sub['id'].tolist() == ss['id'].tolist(), 'id order must match sample_submission'
    assert sub['id'].is_unique
    assert np.isfinite(sub['Exited']).all()
    assert sub['Exited'].between(0, 1).all(), (sub['Exited'].min(), sub['Exited'].max())
    assert not set(tr['id']) & set(te['id'])
    print('submission OK: %d rows, range [%.4f, %.4f]'
          % (len(sub), sub['Exited'].min(), sub['Exited'].max()))
    for f in ['final_leaderboard.csv', 'submission_history.csv']:
        p = os.path.join(OUT, f)
        print('%s: %s' % (f, 'present' if os.path.exists(p) else 'MISSING'))


if __name__ == '__main__':
    main()
