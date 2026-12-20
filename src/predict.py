# -*- coding: utf-8 -*-
"""aum_v3 预测：对 Batch 1–4 出答案表（第一处=Q55，第二处=Q60）。

用法: python predict.py 1 2 3 4
输出: aum_v3/out/batch{k}_answers.xlsx
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import RAW, EXT, OUT  # noqa: E402
import prep  # noqa: E402
import mobility  # noqa: E402
import models  # noqa: E402
from schema import FREQ_ORDER  # noqa: E402

OUT.mkdir(exist_ok=True)


def build_all(df: pd.DataFrame, canteens: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
    f = prep.build_base_features(df)
    f["w_wd"] = mobility.compute_w_i(f, "wd")
    f["w_we"] = mobility.compute_w_i(f, "we")
    teff = mobility.build_teff(f, EXT, list(canteens["name"]))
    f = prep.build_mediators(f, canteens, teff, delivery)
    f = prep.prescreen(f)
    return f


def main():
    batches = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4]
    canteens, delivery = prep.load_external()

    raw = pd.read_excel(RAW)
    labels = prep.extract_labels(raw)
    f_train = build_all(raw, canteens, delivery)

    # 定稿特征清单（筛查产物）
    final_cols = (OUT / "features_final.txt").read_text(encoding="utf-8").split()
    final_cols = [c for c in final_cols if c in f_train.columns]
    print(f"定稿特征 {len(final_cols)} 维")

    # 训练两个模型（第一处/第二处）
    trained = {}
    for key in ("q55", "q60"):
        y = labels[key + "_ord"]
        valid = y.notna()
        Xv = prep.to_matrix(f_train[valid], final_cols)
        m = models.Ensemble().fit(Xv, y[valid].astype(int))
        prob = m.predict_proba(Xv)
        pred_in = prob.argmax(1)
        acc_in = (y[valid].astype(int).values == pred_in).mean()
        print(f"{key} 全量拟合内测 acc: {acc_in:.4f}")
        trained[key] = m

    for k in batches:
        path = Path(RAW).parents[2] / "batch" / f"Batch{k}_Q_Out.xlsx"
        if not path.exists():
            print("跳过 Batch", k, "(文件不存在)")
            continue
        raw_b = pd.read_excel(path)
        fb = build_all(raw_b, canteens, delivery)
        Xb = prep.to_matrix(fb, final_cols)

        qid_col = [c for c in raw_b.columns if str(c).upper().startswith("QID") or str(c) == "序号"]
        ans = pd.DataFrame({
            "QID": raw_b[qid_col[0]] if qid_col else range(1, len(raw_b) + 1),
            "第一处": [FREQ_ORDER[i] for i in trained["q55"].predict_proba(Xb).argmax(1)],
            "第二处": [FREQ_ORDER[i] for i in trained["q60"].predict_proba(Xb).argmax(1)],
            "来源": "aum_v3(44维筛后特征)",
        })
        out_path = OUT / f"batch{k}_answers.xlsx"
        ans.to_excel(out_path, index=False)
        print(f"Batch{k}: {len(ans)} 行 -> {out_path}")
        print(" 第一处:", ans["第一处"].value_counts().to_dict())
        print(" 第二处:", ans["第二处"].value_counts().to_dict())


if __name__ == "__main__":
    main()
