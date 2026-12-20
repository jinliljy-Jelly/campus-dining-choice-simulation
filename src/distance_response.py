# -*- coding: utf-8 -*-
"""数据校验（DESIGN 第 5 节）：距离梯度分层 + τ 调制检验。"""
from __future__ import annotations

import numpy as np
import pandas as pd

ORDER_VALS = [0.0, 1.0, 4.0, 8.0, 14.0, 28.0]


def weekly_freq(y_ord: pd.Series) -> pd.Series:
    return y_ord.map(lambda i: ORDER_VALS[int(i)] if pd.notna(i) else np.nan)


def gradient_binned(df: pd.DataFrame, tcol: str, ycol: str, bins) -> pd.DataFrame:
    d = df[[tcol, ycol]].dropna()
    d = d[d[tcol] <= np.inf]
    cut = pd.cut(d[tcol], bins=bins)
    g = d.groupby(cut, observed=True)[ycol]
    return pd.DataFrame({"mean_freq": g.mean(), "n": g.count(),
                         "se": g.std() / np.sqrt(g.count())})


def run_checks(f: pd.DataFrame, y55_ord: pd.Series) -> dict:
    """①无车/有车分层梯度 ②τ×T_eff 交互（OLS）。"""
    d = pd.DataFrame({
        "T_eff": f["med_T_eff_min_wd"],
        "freq": weekly_freq(y55_ord),
        "no_vehicle": f["no_vehicle"],
        "tau": f["med_tau"].fillna(0.0),
        "grade": f["grade"],
        "dept_group": f["dept_group"],
        "spend": f["spend"],
    }).dropna(subset=["T_eff", "freq", "grade", "spend"])
    d["grade"] = d["grade"].astype(float)
    d["spend"] = d["spend"].astype(float)

    out = {}
    bins = [0, 3, 5, 7, 9, 12, 30]
    for name, sub in [("无车", d[d["no_vehicle"] == 1]),
                      ("有车", d[d["no_vehicle"] == 0]),
                      ("全体", d)]:
        out[f"梯度_{name}"] = gradient_binned(sub, "T_eff", "freq", bins)

    # 分层斜率（组内 OLS，控制年级/院系/开销）
    import statsmodels.api as sm
    slopes = {}
    for name, sub in [("无车", d[d["no_vehicle"] == 1]), ("有车", d[d["no_vehicle"] == 0])]:
        X = pd.get_dummies(sub[["grade", "dept_group", "spend"]].astype(float).copy(),
                           columns=["dept_group"], drop_first=True)
        X["T_eff"] = sub["T_eff"]
        X = sm.add_constant(X.astype(float))
        res = sm.OLS(sub["freq"], X.astype(float)).fit()
        slopes[name] = {"beta_T": res.params["T_eff"], "p": res.pvalues["T_eff"],
                        "n": int(len(sub))}
    out["斜率"] = slopes

    # ② τ 调制：freq ~ T_eff*tau + 控制
    d2 = d.copy()
    d2["T_eff_x_tau"] = d2["T_eff"] * d2["tau"]
    X = pd.get_dummies(d2[["grade", "dept_group", "spend"]].astype(float).copy(),
                       columns=["dept_group"], drop_first=True)
    X[["T_eff", "tau", "T_eff_x_tau"]] = d2[["T_eff", "tau", "T_eff_x_tau"]]
    X = sm.add_constant(X.astype(float))
    res = sm.OLS(d2["freq"], X.astype(float)).fit()
    out["交互"] = {"beta_TxTau": res.params["T_eff_x_tau"], "p": res.pvalues["T_eff_x_tau"],
                  "beta_T": res.params["T_eff"], "beta_tau": res.params["tau"]}
    return out


def format_report(checks: dict) -> str:
    lines = ["## 数据校验（DESIGN 第 5 节）\n"]
    for key, val in checks.items():
        if key.startswith("梯度"):
            lines.append(f"\n### {key}\n")
            lines.append(val.round(3).to_markdown())
        elif key == "斜率":
            lines.append("\n### 分层斜率（β_T 数据区间候选）\n")
            lines.append(pd.DataFrame(val).T.round(4).to_markdown())
        elif key == "交互":
            lines.append("\n### τ 调制检验\n")
            lines.append(pd.Series(val).round(4).to_markdown())
    return "\n".join(lines)
