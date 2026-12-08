"""Shared data loading / feature engineering for the bank churn competition."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RAW_CATS = ['Geography', 'Gender', 'Surname']
BASE = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance',
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
NUM = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
       'HasCrCard', 'IsActiveMember', 'EstimatedSalary']


def load():
    tr = pd.read_csv(os.path.join(DATA, 'train.csv'))
    te = pd.read_csv(os.path.join(DATA, 'test.csv'))
    ss = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
    y = tr['Exited'].astype(int).values
    assert len(tr) == 15000 and len(te) == 10000
    return tr, te, ss, y


def fe(df, mode='v2'):
    """Feature engineering. mode controls how much is added."""
    x = df.copy()
    x['ZeroBalance'] = (x['Balance'] == 0).astype(np.int8)
    x['Age_x_Active'] = x['Age'] * x['IsActiveMember']
    x['Age_x_Products'] = x['Age'] * x['NumOfProducts']
    x['Bal_per_Salary'] = x['Balance'] / (x['EstimatedSalary'] + 1)
    x['Bal_per_Age'] = x['Balance'] / x['Age']
    x['Salary_per_Age'] = x['EstimatedSalary'] / x['Age']
    x['Credit_x_Age'] = x['CreditScore'] * x['Age']
    x['Engaged'] = ((x['IsActiveMember'] == 1) & (x['NumOfProducts'] >= 2)).astype(np.int8)
    x['AgeBin'] = pd.cut(x['Age'], [0, 25, 30, 35, 40, 45, 50, 55, 60, 120], labels=False)
    if mode in ('v2', 'v3'):
        x['Prod_x_Active'] = x['NumOfProducts'].astype(str) + '_' + x['IsActiveMember'].astype(str)
        x['Geo_x_Gender'] = x['Geography'] + '_' + x['Gender']
        x['Geo_x_Prod'] = x['Geography'] + '_' + x['NumOfProducts'].astype(int).astype(str)
        x['AgeBin_x_Active'] = x['AgeBin'].astype(str) + '_' + x['IsActiveMember'].astype(str)
    if mode == 'v3':
        x['Bal_x_Prod'] = x['Balance'] * x['NumOfProducts']
        x['Credit_x_Bal'] = x['CreditScore'] * (x['Balance'] > 0)
        x['Tenure_x_Age'] = x['Tenure'] * x['Age']
    return x


CAT_COLS = ['Geography', 'Gender', 'Surname', 'Prod_x_Active', 'Geo_x_Gender',
            'Geo_x_Prod', 'AgeBin_x_Active']


def to_categorical(x, xt, cats=None):
    """Cast object columns to pandas category with a shared vocabulary."""
    x = x.copy(); xt = xt.copy()
    cols = cats or [c for c in x.columns if x[c].dtype == object]
    for c in cols:
        if c not in x.columns:
            continue
        vocab = sorted(set(x[c].dropna().astype(str).unique()) |
                       set(xt[c].dropna().astype(str).unique()))
        dt = pd.CategoricalDtype(vocab)
        x[c] = x[c].astype(str).astype(dt)
        xt[c] = xt[c].astype(str).astype(dt)
    return x, xt, cols
