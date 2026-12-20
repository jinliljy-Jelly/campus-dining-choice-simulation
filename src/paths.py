# -*- coding: utf-8 -*-
"""aum_v3 路径与全局常量。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Data_Out" / "Data_Out" / "Raw_Out.xlsx"
# 优先使用包内自带数据（自包含交付包），否则回落到共享 aum_campus 产物
_EXT_PKG = ROOT / "aum_v3" / "external"
_EXT_SHARED = ROOT / "aum_campus" / "external"
EXT = _EXT_PKG if (_EXT_PKG / "walk_matrix.csv").exists() else _EXT_SHARED
OUT = ROOT / "aum_v3" / "out"

# 档位周次数中值（(跳过)=0）
ORDER_VALS = [0.0, 1.0, 4.0, 8.0, 14.0, 28.0]
# 每周在校就餐次数假设（午+晚，周末同），用于"外卖比例"换算
MEALS_PER_WEEK = 14.0
# 全校学生规模（扩样目标，公开数约 5 万，含本科生+研究生）
N_TARGET = 50000
