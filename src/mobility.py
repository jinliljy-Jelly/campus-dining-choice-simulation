# -*- coding: utf-8 -*-
"""mobility：交通模式集 × 速度模型 → 个体有效就餐时间 T_eff(i,k)。

两 regime 统一规则（DESIGN 3.2）：
  活动→位置映射：学习/社工/实习 → 系馆片区；睡眠/家庭/休闲 → 宿舍
  w_i(regime) = (学习+社工+实习小时)/(非睡眠小时合计)，Q10/Q11 各自计算
  T_eff(regime,i,k) = [w_i·T_dept(i,k) + (1−w_i)·T_dorm(i,k)]，再对模式取 min_m
假设表（DESIGN 3.1）：walk 72 / bike 180 / ebike 250 m/min；非步行固定开销 2 min。
系馆片区步行时间为近似（直线×1.35 绕行系数），宿舍端用 gdb 路网步行矩阵。
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

SPEED = {"walk": 72.0, "bike": 180.0, "ebike": 250.0}   # m/min
FIXED_MIN = {"walk": 0.0, "bike": 2.0, "ebike": 2.0}    # 取车/锁车
WALK_SPEED = SPEED["walk"]

# 院系组 → 校园片区近似坐标（假设表：用于工作日系馆端）
DEPT_AREA = {
    0: ("信息",   40.0060, 116.3290),
    1: ("土建",   40.0034, 116.3252),
    2: ("机电",   40.0028, 116.3268),
    3: ("理科",   40.0050, 116.3220),
    4: ("经管",   39.9998, 116.3300),
    5: ("人文社科", 40.0020, 116.3320),
    6: ("艺术",   40.0003, 116.3210),
    7: ("书院-工科", 40.0055, 116.3260),
    8: ("书院-理科", 40.0050, 116.3222),
    9: ("书院-人文", 40.0036, 116.3265),
    10: ("其他",  40.0045, 116.3245),
}
DETOUR = 1.35  # 直线→路网绕行系数


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def parse_modes(q7: str, q8: str) -> set:
    """Q7/Q8 → 可用模式集。"""
    s = str(q7)
    modes = {"walk"}
    if "自行车" in s and "电动" not in s.split("自行车")[0][-2:]:
        pass
    if "自行车" in s:
        modes.add("bike")
    if "电动" in s:
        modes.add("ebike")
    # 共享单车（经常使用）视同自行车可用
    if "经常使用" in str(q8):
        modes.add("bike")
    return modes


def mode_time_minutes(d_m: float, modes: set) -> float:
    """给定距离（米），取可用模式的最短时间（分钟）。"""
    best = np.inf
    for m in modes:
        t = d_m / SPEED[m] + FIXED_MIN[m]
        best = min(best, t)
    return float(best)


def load_dorm_walk_minutes(ext_dir) -> pd.DataFrame:
    """gdb 步行矩阵（分钟），index=宿舍键（紫荆N/南区N/双清/校外标签归一）。"""
    wm = pd.read_csv(ext_dir / "walk_matrix.csv")
    wm["key"] = wm["dorm"].astype(str).str.replace(r"[〖〗\[\]（）]", "", regex=True)
    return wm.drop(columns=["dorm", "area"]).set_index("key")


def load_dept_walk_minutes(ext_dir, canteen_names: list[str]) -> pd.DataFrame:
    """院系组 → 各食堂步行分钟（直线×绕行/步行速度，近似，标明）。"""
    can = pd.read_csv(ext_dir / "canteens.csv").set_index("name")
    rows = {}
    for gid, (name, lat, lon) in DEPT_AREA.items():
        vals = {}
        for cn in canteen_names:
            if cn not in can.index:
                continue
            d = haversine_m(lat, lon, can.loc[cn, "lat"], can.loc[cn, "lon"]) * DETOUR
            vals[cn] = d / WALK_SPEED
        rows[gid] = vals
    return pd.DataFrame(rows).T[list(canteen_names)]


def t_eff_for_modes(dorm_minutes_row: pd.Series, dept_minutes_row: pd.Series,
                    modes: set, w_i: float) -> pd.Series:
    """单人的 T_eff 向量（工作日 regime；休息日用 w_i=0 的宿舍端）。

    dorm/dept_minutes_row: 距离用分钟表示的步行时间 → 还原米 → 按模式换算。
    返回各食堂的个体有效时间（分钟）。
    """
    def per_mode_minutes(base_walk_min: pd.Series) -> pd.Series:
        d_m = base_walk_min * WALK_SPEED            # 分钟→米
        out = {}
        for k, d in d_m.items():
            out[k] = mode_time_minutes(float(d), modes)
        return pd.Series(out)

    t_dorm = per_mode_minutes(dorm_minutes_row)
    t_dept = per_mode_minutes(dept_minutes_row)
    return w_i * t_dept + (1 - w_i) * t_dorm


def compute_w_i(df: pd.DataFrame, prefix: str) -> pd.Series:
    """活动→位置权重：w = (学习+社工+实习)/(非睡眠小时合计)。prefix: 'wd' 或 'we'。"""
    non_sleep = df[[f"{prefix}_study", f"{prefix}_social", f"{prefix}_leisure",
                    f"{prefix}_intern", f"{prefix}_family"]].sum(axis=1)
    committed = df[[f"{prefix}_study", f"{prefix}_social", f"{prefix}_intern"]].sum(axis=1)
    w = np.where(non_sleep > 0.5, committed / non_sleep.replace(0, np.nan), 0.0)
    return pd.Series(np.nan_to_num(w, nan=0.0), index=df.index)


def build_teff(df: pd.DataFrame, ext_dir, canteen_names: list[str]) -> dict:
    """主入口。返回三个就餐块的 T_eff：
      'wd'       工作日午餐（出发=系馆/宿舍按 w_wd 混合）
      'wd_home'  工作日晚餐（出发=宿舍，常识假设：晚间返回住处）
      'we'       休息日（出发=系馆/宿舍按 w_we 混合，Q11 同规则）
    """
    dorm_min = load_dorm_walk_minutes(ext_dir)
    dept_min = load_dept_walk_minutes(ext_dir, canteen_names)
    dept_default = pd.DataFrame(dept_min.mean(axis=0)).T.iloc[0]

    def row_for(key):
        if key in dorm_min.index:
            return dorm_min.loc[key]
        return dorm_min.mean(axis=0)

    wd_rows, home_rows, we_rows = [], [], []
    for _, r in df.iterrows():
        modes = parse_modes(r.get("q7_raw", ""), r.get("q8_raw", ""))
        dorm_row = row_for(str(r["dorm_key"]))
        dept_row = dept_min.loc[int(r["dept_group"])] if int(r["dept_group"]) in dept_min.index else dept_default
        w_wd = float(r.get("w_wd", 0.0))
        w_we = float(r.get("w_we", 0.0))
        wd_rows.append(w_wd * per_mode(dept_row, modes) + (1 - w_wd) * per_mode(dorm_row, modes))
        home_rows.append(per_mode(dorm_row, modes))
        we_rows.append(w_we * per_mode(dept_row, modes) + (1 - w_we) * per_mode(dorm_row, modes))
    return {"wd": pd.DataFrame(wd_rows, columns=canteen_names, index=df.index),
            "wd_home": pd.DataFrame(home_rows, columns=canteen_names, index=df.index),
            "we": pd.DataFrame(we_rows, columns=canteen_names, index=df.index)}


def per_mode(base_walk_min: pd.Series, modes: set) -> pd.Series:
    d_m = base_walk_min.astype(float) * WALK_SPEED
    return pd.Series({k: mode_time_minutes(float(d), modes) for k, d in d_m.items()})
