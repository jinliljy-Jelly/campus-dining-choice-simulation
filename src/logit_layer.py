# -*- coding: utf-8 -*-
"""条件 Logit 选择层（DESIGN 第 4 节）+ 现状校准。

final_T(i,k) = mode_time(i,k) + queue(k)，queue(k)=max(0, 6−0.3×窗口数)
P(外卖|i,regime) = sigmoid( logit(p_raw,i) + s_T·min_k final_T(i,k) − s_C·π_i·ΔC(i) + a0 )
食堂份额 = softmax_k( V_ik )，V_ik = −(s_T·final_T(i,k)) − 价格_k + wtp_q·评分_k
最终 = 工作日(5/7) + 休息日(2/7) 加权。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class Beta:
    """效用单位：元当量。s_T=0.3 元/分钟 ↔ 时间价值 18 元/小时 → s_C=0.18 元⁻¹ 同标度。"""
    s_T: float = 0.30      # 元/分钟
    s_C: float = 0.18      # 1/元（=时间价值 18 元/小时）
    wtp_q: float = 3.0     # 元/评分分
    q_del_est: float = 3.8  # 外卖品质基线（假设，标明）
    a0: float = 0.0        # 截距（校准标定）


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def queue_minutes(canteens: pd.DataFrame) -> pd.Series:
    return (canteens.set_index("name")["windows"]
            .map(lambda w: max(0.0, 6.0 - 0.3 * float(w)))
            .reindex(canteens["name"]).values and
            canteens.set_index("name")["windows"].map(lambda w: max(0.0, 6.0 - 0.3 * float(w))))


def final_T(teff_mode: pd.DataFrame, canteens: pd.DataFrame) -> pd.DataFrame:
    """mode 时间矩阵 + 各食堂排队分钟（列广播）。"""
    q = canteens.set_index("name")["windows"].map(lambda w: max(0.0, 6.0 - 0.3 * float(w)))
    cols = [c for c in teff_mode.columns if c in q.index]
    T = teff_mode[cols].add(q[cols], axis=1)
    return T


class ChoiceModel:
    """teff_mode（不含排队）+ 食堂属性 → 可对不同 a0/Beta/方案重复求 P(外卖)。"""

    def __init__(self, f: pd.DataFrame, prob_matrix: np.ndarray,
                 teff_mode: dict[str, pd.DataFrame], canteens: pd.DataFrame,
                 order_vals=(0, 1, 4, 8, 14, 28), p_raw_range=(0.05, 0.95)):
        exp_freq = prob_matrix @ np.asarray(order_vals, dtype=float)
        p_ind = np.clip(exp_freq / order_vals[-1], 0, 1)
        p_raw = p_raw_range[0] + (p_raw_range[1] - p_raw_range[0]) * p_ind
        self.logit_raw = _logit(p_raw)
        self.pi = pd.Series(f["med_pi"]).fillna(1.0).to_numpy()        # 缺失回退中位（=1）
        self.deltaC = pd.Series(f["med_deltaC"]).fillna(0.0).to_numpy()
        self.teff_mode = teff_mode
        self.canteens = canteens
        self.p_ind = p_ind
        self.exp_freq = exp_freq
        self.regimes = list(teff_mode.keys())          # ('wd','wd_home','we')
        self.regime_weights = {"wd": 5/14, "wd_home": 5/14, "we": 4/14}
        self._finalT = {r: final_T(teff_mode[r], canteens) for r in self.regimes}
        # 最优食堂（final_T 最小）的评分，供品质差项使用
        can_rating = canteens.set_index("name")["rating"]
        self._A_best = {}
        for r in self.regimes:
            best_name = self._finalT[r].idxmin(axis=1).map(
                lambda n: n if n in can_rating.index else can_rating.index[0])
            self._A_best[r] = best_name.map(can_rating).to_numpy()

    def p_del(self, regime: str, beta: Beta) -> pd.Series:
        """二项 logit：外卖 vs 最优食堂（效用差，含时间/价格/品质三通道）。"""
        T = self._finalT[regime].min(axis=1).to_numpy()
        A_best = self._A_best[regime]
        x = (beta.a0 + beta.s_T * T - beta.s_C * self.pi * self.deltaC
             + beta.s_C * beta.wtp_q * (A_best - beta.q_del_est))
        return pd.Series(_sigmoid(self.logit_raw + x), index=self._finalT[regime].index)

    def combined(self, beta: Beta) -> tuple[pd.Series, pd.DataFrame]:
        ps, shares = [], []
        for regime, weight in self.regime_weights.items():
            T = self._finalT[regime]
            ps.append(weight * self.p_del(regime, beta))
            can = self.canteens.set_index("name").reindex(T.columns)
            V = -(beta.s_T * T.to_numpy()) - can["price"].to_numpy()[None, :] \
                + beta.wtp_q * can["rating"].to_numpy()[None, :]
            Z = V - V.mean(axis=1, keepdims=True)
            E = np.exp(np.clip(Z, -30, 30))
            shares.append(weight * pd.DataFrame(E / E.sum(axis=1, keepdims=True),
                                                index=T.index, columns=T.columns))
        return pd.concat(ps).groupby(level=0).sum(), pd.concat(shares).groupby(level=0).sum()

    def calibrate_a0(self, target_p: float, beta: Beta,
                     grid=np.arange(-3, 3.01, 0.05)) -> float:
        best_a0, best_err = 0.0, np.inf
        for a0 in grid:
            b = Beta(s_T=beta.s_T, wtp_q=beta.wtp_q, s_C=beta.s_C, a0=float(a0))
            p = self.combined(b)[0]
            err = abs(float(p.mean()) - target_p)
            if err < best_err:
                best_err, best_a0 = err, float(a0)
        return best_a0
