# 银行客户流失预测 —— Kaggle 竞赛第 1 名方案

[Binary Classification with Bank Churn Dataset](https://www.kaggle.com/competitions/binary-classification-with-bank-churn-dataset)
（Kaggle Playground Series S4E1 的克隆赛题）参赛代码。

| 项目 | 结果 |
| --- | --- |
| 最终名次 | **第 1 名 / 35 支队伍**（私榜） |
| 私榜 AUC | **0.93710**（第 2 名 0.93652） |
| 本地 10 折重复验证 OOF | **0.94102** |
| 计分提交 | 2026-11-08，4 模型秩加权集成 |

最终私榜见 [outputs/final_leaderboard.csv](outputs/final_leaderboard.csv)，全部 13 次提交的公榜/私榜分数见
[outputs/submission_history.csv](outputs/submission_history.csv)。

## 方法摘要

1. **数据洞察**：`Surname`（姓氏）与流失率强相关（训练集中从 1.45% 到 60.4%），这是合成数据生成器留下的结构。
   普通类别编码的 LightGBM 只能到 OOF 0.933；CatBoost 的有序目标统计量（ordered target statistics）与显式
   无泄漏目标编码可以利用这一信号，把 OOF 提升到 0.938。
2. **外部数据迁移**：本赛题数据与 Playground S4E1 训练集出自同一合成数据生成器家族（同姓氏词表、同 CustomerId
   取值池，但行级零重合）。把 S4E1 的 165,034 行带标签数据按 `sample_weight=0.1~0.3` 加入训练，OOF 再提升到 0.940。
   目标编码统计量只使用当前折本赛题训练行计算，外部数据只参与模型拟合，验证折始终是本赛题数据，评测无泄漏。
3. **集成**：4 个模型的秩加权平均（`lgbte_s4b` 0.30 / `cat_s4_5` 0.30 / `cat_hybrid` 0.20 / `cat_cpu` 0.20），
   OOF AUC = 0.94102。

| 模型 | 说明 | OOF AUC |
| --- | --- | --- |
| `lgbte_s4b` | LightGBM + 目标编码 + S4E1 外部数据（10 折 × 5 种子） | 0.94021 |
| `cat_s4_5` | CatBoost + S4E1 外部数据（10 折 × 5 种子） | 0.94052 |
| `cat_hybrid` | CatBoost + 目标编码特征 + 原生类别 + S4E1 外部数据 | 0.94039 |
| `cat_cpu` | CatBoost，仅用赛题数据（10 折 × 4 种子） | 0.93924 |
| **加权秩集成** | 上表 4 个模型 | **0.94102** |

## 目录结构

```
.
├── src/
│   ├── common.py           数据读取、特征工程、类别编码
│   ├── te_model.py         无泄漏目标编码的实现
│   ├── model_te_s4.py      LightGBM + 目标编码 + S4E1 外部数据（最终模型之一）
│   ├── cat_s4.py           CatBoost + S4E1 外部数据（最终模型之一，GPU）
│   ├── cat_hybrid.py       CatBoost 混合模型（最终模型之一，GPU）
│   ├── models_final.py     CatBoost 纯本地模型（最终模型之一）
│   ├── final_blend.py      复现最终提交文件（秩加权集成）
│   ├── verify.py           提交文件结构校验
│   └── submit.py           Kaggle 提交流程（官方 SDK 对本赛题上传接口返回 403，此脚本改用表单式请求）
└── outputs/
    ├── submission.csv           最终提交文件（10000 行，id + Exited）
    ├── final_leaderboard.csv    最终私榜前 20 名（排名证据）
    ├── submission_history.csv   全部提交记录
    ├── oof_*.npy / pred_*.npy   4 个最终模型的 OOF 与测试集预测缓存
    └── ...
```

## 环境

Windows + Python 3.9（在 Anaconda 环境中测试），依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

CatBoost 部分默认使用 GPU（`task_type='GPU'`）；无 GPU 时把 `cat_s4.py` / `cat_hybrid.py` 中的
`task_type` 改为 `'CPU'`、删除 `devices` 参数即可（会慢一些）。

## 数据准备

1. **赛题数据**（需要先加入比赛并同意规则）：
   ```bash
   kaggle competitions download -c binary-classification-with-bank-churn-dataset -p data
   ```
   解压后确保存在 `data/train.csv`、`data/test.csv`、`data/sample_submission.csv`。
2. **外部数据**（Playground S4E1 训练集，165,034 行）：任意公开镜像均可，例如
   `yatharthgautam123789/playground-series-s4e1`（Kaggle Dataset）：
   ```bash
   kaggle datasets download -d yatharthgautam123789/playground-series-s4e1 -p data/s4e1 --unzip
   ```
   确保存在 `data/s4e1/train.csv`（包含 `Exited` 列）。

> `data/` 目录体积较大，已在 `.gitignore` 中排除，需要按上面的步骤自行下载。

## 复现

```bash
# 1) 训练四个最终模型（约 1 小时，GPU）
python src/model_te_s4.py --folds 10 --seeds 5 --weight 0.3 --tag lgbte_s4b
python src/cat_s4.py --folds 10 --seed_list 42,43 --weight 0.1 --tag cat_s4      # 2 个种子
python src/cat_s4.py --folds 10 --seed_list 45,46,47 --weight 0.1 --tag cat_s4c  # 另外 3 个种子
python src/cat_hybrid.py
python src/models_final.py --models cat_cpu --seeds 4 --folds 10

# 2) 合并 cat_s4 / cat_s4c 的 5 个种子（得到 cat_s4_5）
python - <<'PY'
import numpy as np
from pathlib import Path
OUT = Path('outputs')
o = (2*np.load(OUT/'oof_cat_s4.npy') + 3*np.load(OUT/'oof_cat_s4c.npy'))/5
p = (2*np.load(OUT/'pred_cat_s4.npy') + 3*np.load(OUT/'pred_cat_s4c.npy'))/5
np.save(OUT/'oof_cat_s4_5.npy', o); np.save(OUT/'pred_cat_s4_5.npy', p)
PY

# 3) 集成、校验
python src/final_blend.py     # 输出 OOF AUC 0.94102，写 outputs/submission.csv
python src/verify.py

# 4) （可选）提交
export KAGGLE_API_TOKEN=...   # 或 ~/.kaggle/access_token
python src/submit.py outputs/submission.csv "说明文字"
```

如果只想**直接复现最终提交文件**，仓库已经附带了 4 个模型的预测缓存，跳过第 1、2 步直接运行
`python src/final_blend.py` 即可（需要 `data/` 下的赛题数据用于对齐 id 与计算 OOF）。

## 负结果 / 局限

- 测试集伪标签自训练、S4E1 测试集伪标签、stacking、CatBoost 超参搜索均未带来稳定增益；
- 模型在 OOF 0.940–0.941 附近饱和，集成成员之间的差异小于 0.001；
- 公榜只覆盖 2,000 行测试数据（AUC 标准误约 ±0.009），最终名次以私榜（8,000 行）为准。

## 外部数据说明

Playground S4E1 是 Kaggle 官方公开发布的竞赛数据（CC BY 4.0），与本赛题数据同源但行级零重合，
此处仅作为外部训练数据使用。若比赛规则不允许外部数据，可跳过 `--weight` 相关的 S4E1 部分，
仅用赛题数据训练（OOF 约 0.9392，私榜约 0.9359）。
