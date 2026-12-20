# -*- coding: utf-8 -*-
"""人群聚合（DESIGN 阶段 5）：扩样、食堂/外卖比例、各食堂就餐人数、容量匹配、分区变化。"""
from __future__ import annotations

import numpy as np
import pandas as pd

MEALS_PER_WEEK = 14.0
TURNOVER = 2.0  # 午餐时段翻台率假设（座位数×2 = 可接待人次/餐段）


def expand_weights(f: pd.DataFrame, n_target: int) -> pd.Series:
    """扩样权重：样本 → 全校（均匀缩放；按 院系×年级×住宿 联合分布的结构保留在样本中）。"""
    return pd.Series(n_target / len(f), index=f.index)


def aggregate(p_del: pd.Series, share: pd.DataFrame, f: pd.DataFrame,
              canteens: pd.DataFrame, n_target: int = 50000) -> dict:
    w = expand_weights(f, n_target)
    n_person = w
    meal_del = p_del * MEALS_PER_WEEK                  # 每人每周外卖次数
    meal_can = (1 - p_del) * MEALS_PER_WEEK            # 每人每周食堂次数

    total_meals = float((meal_del * n_person).sum())
    delivery_share = float((meal_del * n_person).sum() / ((meal_del + meal_can) * n_person).sum())

    # 各食堂每周就餐人次（午餐口径：每周食堂次数 × 份额 × 人数 ÷ 2 → 每餐段）
    can_meals_week = share.mul(meal_can * n_person, axis=0)      # 每人×食堂 周人次
    canteen_totals = can_meals_week.sum(axis=0)
    per_session = canteen_totals / (MEALS_PER_WEEK / 2)          # 每周 2 餐段/天 → 单餐段人次

    can = canteens.set_index("name")
    capacity = can["seats"] * TURNOVER
    load = (per_session / capacity).rename("负荷率")

    # 分区（住宿片区）
    zone = f["dorm_area"]
    zone_del = (p_del * n_person).groupby(zone).sum() / n_person.groupby(zone).sum()

    return {
        "delivery_share": delivery_share,
        "canteen_person_per_session": per_session.round(0),
        "load": load.round(3),
        "zone_delivery_share": zone_del.round(4),
        "total_meals_per_week": total_meals,
    }


def compare_tables(base: dict, plan: dict, plan_name: str) -> pd.DataFrame:
    rows = []
    keys = sorted(set(base["canteen_person_per_session"].index) | set(plan["canteen_person_per_session"].index))
    for k in keys:
        b = float(base["canteen_person_per_session"].get(k, 0))
        p = float(plan["canteen_person_per_session"].get(k, 0))
        rows.append({"食堂": k, "基准人数/餐段": b, "方案人数/餐段": p,
                     "变化": p - b, "变化率": (p - b) / b if b else np.nan,
                     "基准负荷率": float(base["load"].get(k, np.nan)),
                     "方案负荷率": float(plan["load"].get(k, np.nan))})
    df = pd.DataFrame(rows)
    df.attrs["delivery_share_base"] = base["delivery_share"]
    df.attrs["delivery_share_plan"] = plan["delivery_share"]
    return df


def summary_line(base: dict, plan: dict, plan_name: str) -> str:
    d = (plan["delivery_share"] - base["delivery_share"]) * 100
    return f"{plan_name}: 外卖比例 {base['delivery_share']*100:.2f}% → {plan['delivery_share']*100:.2f}% ({d:+.2f}pp)"
