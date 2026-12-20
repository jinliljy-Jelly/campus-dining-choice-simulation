# -*- coding: utf-8 -*-
"""aum_v3 模型：集成基线 + 特征筛查（DESIGN 1.9 第二步）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

FREQ_ORDER = ["(跳过)", "每周1次或更低", "每周2-3次", "每周4-6次", "每天1次", "每天2次或以上"]


def make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0, random_state=42)


class Ensemble:
    """HGB + 有序累积 + 两阶段，概率平均（与 aum_campus 同构，独立实现）。"""

    def __init__(self, n_classes=6):
        self.n = n_classes

    def fit(self, X, y):
        self.models = []
        self.models.append(make_hgb().fit(X, y))
        ord_models = []
        for k in range(self.n - 1):
            m = make_hgb()
            m.fit(X, (y > k).astype(int))
            ord_models.append(m)
        self._ord = ord_models
        skip = make_hgb().fit(X, (y == 0).astype(int))
        mask = y > 0
        multi = make_hgb().fit(X[mask], y[mask])
        self._classes = np.unique(y[mask])
        self.models += [skip, multi]
        self._skip, self._multi = skip, multi
        return self

    def predict_proba(self, X):
        p1 = self.models[0].predict_proba(X)
        cum = np.column_stack([m.predict_proba(X)[:, 1] for m in self._ord])
        cum = np.minimum.accumulate(cum, axis=1)
        p2 = np.zeros((len(X), self.n))
        p2[:, 0] = 1 - cum[:, 0]
        for k in range(1, self.n - 1):
            p2[:, k] = cum[:, k - 1] - cum[:, k]
        p2[:, -1] = cum[:, -1]
        p_skip = self._skip.predict_proba(X)[:, 1]
        p_multi = self._multi.predict_proba(X)
        p3 = np.zeros((len(X), self.n))
        p3[:, 0] = p_skip
        for j, c in enumerate(self._classes):
            p3[:, c] = (1 - p_skip) * p_multi[:, j]
        return (p1 + p2 + p3) / 3.0


def group_cv(X, y, groups, n_splits=5):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, f1s = [], []
    proba = np.zeros((len(y), len(FREQ_ORDER)))
    for tr, te in skf.split(X, y, groups):
        m = Ensemble().fit(X.iloc[tr], y.iloc[tr])
        proba[te] = m.predict_proba(X.iloc[te])
        pred = proba[te].argmax(1)
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, average="macro", zero_division=0))
    return float(np.mean(accs)), float(np.mean(f1s)), proba


def screen_features(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                    acc_drop: float = 0.05, f1_drop: float = 0.1,
                    max_iter_cols: int | None = None):
    """数据驱动筛除：先全量 CV，再对每列做置换检验。返回保留列清单与报告 DataFrame。"""
    acc0, f10, _ = group_cv(X, y, groups)
    report = []
    cols = list(X.columns) if max_iter_cols is None else list(X.columns)[:max_iter_cols]
    skf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=7)
    tr, te = next(skf.split(X, y, groups))
    m = Ensemble().fit(X.iloc[tr], y.iloc[tr])
    base = m.predict_proba(X.iloc[te])
    base_acc = accuracy_score(y.iloc[te], base.argmax(1))
    base_f1 = f1_score(y.iloc[te], base.argmax(1), average="macro", zero_division=0)
    rng = np.random.RandomState(0)
    for c in cols:
        Xp = X.iloc[te].copy()
        Xp[c] = rng.permutation(Xp[c].values)
        pr = m.predict_proba(Xp)
        acc = accuracy_score(y.iloc[te], pr.argmax(1))
        f1 = f1_score(y.iloc[te], pr.argmax(1), average="macro", zero_division=0)
        report.append({"feature": c, "acc_drop_pp": (base_acc - acc) * 100,
                       "f1_drop_pp": (base_f1 - f1) * 100})
    rep = pd.DataFrame(report)
    rep["keep"] = (rep["acc_drop_pp"] >= acc_drop) | (rep["f1_drop_pp"] >= f1_drop)
    return rep.sort_values("acc_drop_pp", ascending=False), (acc0, f10)
