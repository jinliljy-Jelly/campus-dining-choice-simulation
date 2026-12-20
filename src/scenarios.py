# -*- coding: utf-8 -*-
"""方案推演（DESIGN 阶段 6）：Plan1–4 + β_T 敏感性。

每个方案只改对应中介变量输入：
  Plan1 观畴园扩容30%      → windows 14→18（排队 q(k)↓，final_T 变）
  Plan2 紫荆园增窗口+夜宵   → windows 16→19（≈+20%）
  Plan3 南区增设食堂       → 新增食堂列（T_eff 矩阵扩列重算）
  Plan4 组合              → Plan2 + 紫荆园评分 +0.3（V_k 品质通道）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aggregate import aggregate, compare_tables, summary_line
from logit_layer import Beta, ChoiceModel
from mobility import haversine_m, WALK_SPEED, DETOUR, per_mode


def canteens_variant(base: pd.DataFrame, **changes) -> pd.DataFrame:
    c = base.copy()
    for name, cols in changes.items():
        for col, val in cols.items():
            c.loc[c["name"] == name, col] = val
    return c


def add_south_canteen(teff_wd: pd.DataFrame, teff_we: pd.DataFrame,
                      canteens: pd.DataFrame, dorm_coords: pd.DataFrame,
                      dorm_keys: pd.Series) -> tuple:
    """Plan3：新增'东区食堂(新)'，双清公寓旁（全校最远宿舍区）。

    dorm_keys: 与 teff 行对齐的宿舍键（f['dorm_key']）。
    新列时间 = 距离/步行速度（近似：新增食堂距双清近，模式差异小，标明）。
    """
    new_name = "东区食堂(新)"
    new_lat, new_lon = 40.0110, 116.3360
    can = pd.concat([canteens, pd.DataFrame([{
        "name": new_name, "lat": new_lat, "lon": new_lon, "windows": 10, "seats": 400,
        "price": 12, "rating": 4.0, "open_late": 1}])], ignore_index=True)

    def extend(T: pd.DataFrame) -> pd.DataFrame:
        T2 = T.copy()
        vals = []
        for idx in T2.index:
            key = str(dorm_keys.loc[idx])
            if key in dorm_coords.index:
                d = haversine_m(dorm_coords.loc[key, "lat"], dorm_coords.loc[key, "lon"],
                                new_lat, new_lon) * DETOUR
            elif key.startswith("双清"):
                d = 400.0
            else:
                d = 1500.0   # 校外/未知键回退
            vals.append(d / WALK_SPEED)
        T2[new_name] = vals
        return T2
    return can, extend(teff_wd), extend(teff_we)


def run_plans(f: pd.DataFrame, prob_matrix: np.ndarray,
              teff_mode: dict,   # {'wd','wd_home','we'}
              canteens: pd.DataFrame, dorm_coords: pd.DataFrame,
              beta: Beta, n_target: int = 50000) -> tuple[dict, dict, pd.DataFrame]:
    """返回 (results, base_agg, summary_df)。results[name] = {'agg','table','summary'}"""
    results = {}

    base_cm = ChoiceModel(f, prob_matrix, teff_mode, canteens)
    base_combined = base_cm.combined(beta)
    base_agg = aggregate(*base_combined, f, canteens, n_target)
    results["基准(现状)"] = {"agg": base_agg, "table": None, "summary": "基准"}

    plans = [
        ("Plan1 观畴园扩容30%", canteens_variant(canteens, **{"观畴园": {"windows": 18}}),
         teff_mode, teff_mode),
        ("Plan2 紫荆园增窗口20%", canteens_variant(canteens, **{"紫荆园": {"windows": 19}}),
         teff_mode, teff_mode),
        ("Plan3 双清增设食堂", *add_south_canteen(teff_mode["wd"], teff_mode["we"], canteens, dorm_coords, f["dorm_key"])),
        ("Plan4 组合(Plan2+评分+0.3)", canteens_variant(canteens, **{"紫荆园": {"windows": 19, "rating": 4.4}}),
         teff_mode, teff_mode),
    ]
    summaries = [("基准(现状)", base_agg["delivery_share"], None)]
    for name, can_v, tw, twe in plans:
        if isinstance(tw, dict):
            teff_v = tw
        else:
            teff_v = {"wd": tw, "wd_home": teff_mode["wd_home"], "we": twe}
        cm_v = ChoiceModel(f, prob_matrix, teff_v, can_v)
        combined_v = cm_v.combined(beta)
        agg_v = aggregate(*combined_v, f, can_v, n_target)
        table = compare_tables(base_agg, agg_v, name)
        results[name] = {"agg": agg_v, "table": table,
                         "summary": summary_line(base_agg, agg_v, name)}
        summaries.append((name, agg_v["delivery_share"], table))

    summary_df = pd.DataFrame(
        [{"方案": n, "外卖比例": round(s * 100, 2),
          "较基准pp": round((s - base_agg["delivery_share"]) * 100, 2)}
         for n, s, _ in summaries])
    results["_summary"] = summary_df
    return results, base_agg, summary_df


def sensitivity(cm_factory, plans_specs, f, n_target, s_T_grid=(0.1, 0.3, 0.6)) -> pd.DataFrame:
    """β_T 敏感性：不同 s_T 下各方案的外卖比例降幅排序是否一致。"""
    rows = []
    for s_T in s_T_grid:
        beta = Beta(s_T=s_T)
        for name, can_v, tw, twe in plans_specs:
            cm = cm_factory(can_v, tw, twe)
            agg = aggregate(*cm.combined(beta), f, can_v, n_target)
            rows.append({"s_T": s_T, "方案": name,
                         "外卖比例%": round(agg["delivery_share"] * 100, 2)})
    return pd.DataFrame(rows)
