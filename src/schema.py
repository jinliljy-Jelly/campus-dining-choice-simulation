# -*- coding: utf-8 -*-
"""列名解析：按题号（1、2、3…）分组，不依赖列位置。

训练集 Raw_Out.xlsx 与测试集 Batch*_Q_Out.xlsx 的列顺序不同：
  Raw : 序号 / 提交答卷时间 / 所用时间 / Q1..Q21 / Q38..Q65
  Batch: QID / 所用时间 / Q1..Q21 / Q64 / Q65
按题号分组后按"题内第几列"对齐，训练与预测共用同一套规则。
"""
from __future__ import annotations

import re

QUESTION_RE = re.compile(r"^\s*(\d{1,3})\s*[、]")

# 测试行可用（Batch 文件里存在的）题号
AVAILABLE_QUESTIONS = list(range(1, 22)) + [64, 65]

# 街区赛道两个目标
TARGETS = {
    "q55": {"q": 55, "sub": 0, "label": "第一处·点外卖频率"},
    "q60": {"q": 60, "sub": 0, "label": "第二处·点外卖频率"},
}

FREQ_ORDER = [
    "(跳过)",
    "每周1次或更低",
    "每周2-3次",
    "每周4-6次",
    "每天1次",
    "每天2次或以上",
]


def question_columns(columns) -> dict[int, list[str]]:
    """返回 {题号: [该题的各子列，按出现顺序]}。"""
    groups: dict[int, list[str]] = {}
    for c in columns:
        m = QUESTION_RE.match(str(c))
        if not m:
            continue
        groups.setdefault(int(m.group(1)), []).append(c)
    return groups


def qcol(groups: dict[int, list[str]], q: int, sub: int = 0) -> str | None:
    cols = groups.get(q)
    if not cols or sub >= len(cols):
        return None
    return cols[sub]


def available_signature(groups: dict[int, list[str]]) -> tuple:
    """该数据表覆盖了哪些题、各题几列——用于训练/测试一致性自检。"""
    return tuple((q, len(groups[q])) for q in sorted(groups) if q in AVAILABLE_QUESTIONS)
