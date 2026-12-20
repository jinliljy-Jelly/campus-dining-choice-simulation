# -*- coding: utf-8 -*-
"""aum_v3 表征：52 列基础特征 + 个体化中介变量（T_eff/ΔC/τ_i/π_i）+ 特征筛查。"""
from __future__ import annotations

import html
import re
import numpy as np
import pandas as pd

from schema import question_columns, qcol, FREQ_ORDER

BAND_TO_HOURS = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0,
                 "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
AGE_MID = {"16岁或以下": 16, "17-18": 17.5, "19-20": 19.5,
           "21-22": 21.5, "23-24": 23.5, "24岁以上": 25}
GRADE_MAP = {"大一": 1, "大二": 2, "大三": 3, "大四": 4, "大五": 5,
             "硕士一年级": 6, "硕士二年级": 7, "硕士三年级或以上": 8,
             "博士一年级（含直博）": 9, "博士二年级（含直博）": 10,
             "博士三年级（含直博）": 11, "博士四年级或以上（含直博）": 12,
             "工程博士": 11}
SPEND_MID = {"500以下": 250, "500-1000": 750, "1000-2000": 1500,
             "2000-3000": 2500, "3000-5000": 4000, "5000元以上": 6000}
DORM_AREA_CODES = {"紫荆": 0, "南区": 1, "双清": 2, "校外": 3, "其他": 4, "未知": 5}
DEPT_GROUPS = [
    ("信息", ("电子", "电机", "计算机", "软件", "自动化", "微电子", "集成电路", "信息", "网研")),
    ("土建", ("建筑", "规划", "景观", "土木", "水利", "环境", "建设管理", "房地产")),
    ("机电", ("机械", "精密仪器", "精仪", "车辆", "航天", "航空", "工程物理", "工物", "核", "能源", "动力")),
    ("理科", ("数学", "物理", "化学", "化工", "材料", "生命", "生物", "医学", "药", "地球", "地学")),
    ("经管", ("经济", "管理", "金融", "会计", "公管", "公共管理")),
    ("人文社科", ("人文", "社科", "社会", "法学", "新闻", "传播", "外语", "中文", "历史", "哲学", "教育", "心理", "马克思")),
    ("艺术", ("美术", "艺术", "音乐")),
    ("书院-工科", ("未央", "行健", "自强", "为先")),
    ("书院-理科", ("致理", "探微", "求真")),
    ("书院-人文", ("日新", "新雅")),
]
DEPT_GROUP_CODES = {name: i for i, (name, _) in enumerate(DEPT_GROUPS)}
DEPT_GROUP_CODES["其他"] = len(DEPT_GROUPS)

MODE_KEYS = ("自行车", "电动车", "步行", "公交车", "地铁", "打车")

# ---- 特征筛查（DESIGN 1.9） -------------------------------------------------
PRESCREEN_DROP_PATTERNS = []          # 运营商组按列名删除
PRESCREEN_DROP_GROUPS = ["carrier"]   # 组名标记
CANDIDATE_GROUPS = ["mode_offcampus", "q18_spend"]


def clean_text(x):
    if pd.isna(x):
        return np.nan
    s = html.unescape(str(x))
    return s.replace("〖", "[").replace("〗", "]").strip()


def _num(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    m = re.search(r"-?\d+(?:\.\d+)?", str(x).replace(",", ""))
    return float(m.group()) if m else np.nan


def parse_dorm(v):
    if pd.isna(v):
        return "未知", np.nan
    s = clean_text(v)
    if "紫荆" in s:
        area = "紫荆"
    elif "学生公寓" in s:
        area = "南区"
    elif "双清" in s:
        area = "双清"
    elif "校外" in s:
        area = "校外"
    else:
        area = "其他"
    m = re.search(r"(\d+)\s*号楼", s)
    return area, (float(m.group(1)) if m else np.nan)


def _norm_key(s: str) -> str:
    return re.sub(r"[〖〗\[\]（）]", "", str(s))


def dept_group(v) -> int:
    if pd.isna(v):
        return DEPT_GROUP_CODES["其他"]
    s = clean_text(v)
    for name, keys in DEPT_GROUPS:
        if any(k in s for k in keys):
            return DEPT_GROUP_CODES[name]
    return DEPT_GROUP_CODES["其他"]


def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """52 列 → 基础表征（约 90 维）。df 可为训练集或 Batch。"""
    g = question_columns(df.columns)
    f = pd.DataFrame(index=df.index)

    def col(q, sub=0):
        name = qcol(g, q, sub)
        return df[name] if name is not None else pd.Series(np.nan, index=df.index)

    gender = col(1).map(clean_text)
    f["male"] = (gender == "男").astype(int)
    f["female"] = (gender == "女").astype(int)
    f["age"] = col(2).map(clean_text).map(AGE_MID)
    f["grade"] = col(5).map(clean_text).map(GRADE_MAP)
    f["dept_group"] = col(3).map(dept_group)

    dorm = col(6).map(parse_dorm)
    f["_q6_raw"] = col(6).map(clean_text).fillna("")
    f["dorm_area"] = [d[0] for d in dorm]
    f["dorm_area_code"] = f["dorm_area"].map(DORM_AREA_CODES).fillna(5).astype(int)
    f["dorm_bldg"] = [d[1] for d in dorm]
    f["dorm_offcampus"] = (f["dorm_area"] == "校外").astype(int)
    # dorm_key：紫荆N/南区N/双清/校外归一标签（与 walk_matrix dorm 键一致）
    def dorm_key(row):
        area, b = row["dorm_area"], row["dorm_bldg"]
        if area in ("紫荆", "南区") and pd.notna(b):
            return f"{area}{int(b)}"
        if area == "双清":
            return "双清"
        raw = row.get("_q6_raw", "")
        return _norm_key(raw) if raw else area
    f["dorm_key"] = f.apply(dorm_key, axis=1)

    veh = col(7).map(clean_text)
    f["q7_raw"] = veh.fillna("")
    f["q8_raw"] = col(8).map(clean_text).fillna("")
    f["has_bike"] = f["q7_raw"].str.contains("自行车", regex=False).astype(int)
    f["has_ebike"] = f["q7_raw"].str.contains("电动", regex=False).astype(int)
    f["no_vehicle"] = (f["q7_raw"].str.strip() == "都没有").astype(int)
    SHARE = {"从不使用": 0, "偶尔使用": 1, "经常使用": 2}
    f["share_bike"] = col(8).map(clean_text).map(SHARE)
    f["spend"] = col(9).map(lambda v: SPEND_MID.get(str(clean_text(v)).replace("元", ""), np.nan))

    for i, name in enumerate(["wd_study", "wd_social", "wd_leisure", "wd_intern", "wd_family", "wd_sleep"]):
        f[name] = col(10, i).map(clean_text).map(BAND_TO_HOURS)
    for i, name in enumerate(["we_study", "we_social", "we_leisure", "we_intern", "we_family", "we_sleep"]):
        f[name] = col(11, i).map(clean_text).map(BAND_TO_HOURS)
    f["wd_committed"] = f[["wd_study", "wd_social", "wd_intern"]].sum(axis=1, min_count=1)
    f["we_committed"] = f[["we_study", "we_social", "we_intern"]].sum(axis=1, min_count=1)
    f["wd_free"] = (24 - f[["wd_sleep", "wd_study", "wd_social", "wd_intern", "wd_family"]].sum(axis=1, min_count=1)).clip(lower=0)
    f["we_free"] = (24 - f[["we_sleep", "we_study", "we_social", "we_intern", "we_family"]].sum(axis=1, min_count=1)).clip(lower=0)
    f["sleep_gap"] = f["we_sleep"] - f["wd_sleep"]

    f["q13_online"] = col(13, 0).map(_num)
    f["q13_oncampus"] = col(13, 1).map(_num)
    f["q13_offcampus"] = col(13, 2).map(_num)
    f["q14_offcampus"] = col(14, 1).map(_num)
    f["q15_offcampus"] = col(15, 1).map(_num)
    f["q16_offcampus"] = col(16, 1).map(_num)
    f["offcampus_mean"] = f[["q14_offcampus", "q15_offcampus", "q16_offcampus"]].mean(axis=1)

    act = ["shop", "med", "study", "exercise"]
    for i, a in enumerate(act):
        f[f"q17_dur_{a}"] = col(17, i).map(_num)
    for i, a in enumerate(["shop", "study", "exercise"]):
        f[f"q18_spend_{a}"] = col(18, i).map(_num)
    f["n_out_activity"] = (f[[f"q17_dur_{a}" for a in act]] > 0).sum(axis=1)
    for i, a in enumerate(act):
        mode = col(19, i).map(clean_text)
        for k in MODE_KEYS:
            f[f"mode_{k}_{a}"] = mode.fillna("").str.contains(k, regex=False).astype(int)
        f[f"q20_time_{a}"] = col(20, i).map(_num)
        f[f"q21_maxtime_{a}"] = col(21, i).map(_num)
        f[f"tol_gap_{a}"] = (f[f"q21_maxtime_{a}"] - f[f"q20_time_{a}"]).clip(lower=0)
    f["maxtime_max"] = f[[f"q21_maxtime_{a}" for a in act]].max(axis=1)
    f["maxtime_mean"] = f[[f"q21_maxtime_{a}" for a in act]].mean(axis=1)
    f["time_mean"] = f[[f"q20_time_{a}" for a in act]].mean(axis=1)

    plat = col(64).map(clean_text)
    f["plat_meituan"] = (plat == "美团").astype(int)
    f["plat_eleme"] = (plat == "饿了么").astype(int)
    f["plat_other"] = (plat.notna() & ~plat.isin(["美团", "饿了么", "(跳过)"])).astype(int)
    f["plat_missing"] = (plat.isna() | (plat == "(跳过)")).astype(int)
    tol = col(65).map(clean_text)
    f["delivery_tol"] = tol.replace("(跳过)", np.nan).map(_num)
    f["delivery_tol_missing"] = f["delivery_tol"].isna().astype(int)

    if "所用时间" in df.columns:
        f["duration_sec"] = df["所用时间"].map(_num)
        f["fast_answer"] = (f["duration_sec"] < 120).astype(int)
    return f


def build_mediators(f: pd.DataFrame, canteens: pd.DataFrame, teff: dict[str, pd.DataFrame],
                    delivery: pd.DataFrame) -> pd.DataFrame:
    """中介变量：T_eff（两 regime）、ΔC、τ_i、π_i。"""
    price_by_area = canteens.set_index("name")["price"]
    can_names = list(canteens["name"])

    # 最近食堂 / top3 平均（每 regime）
    for regime in ("wd", "we"):
        T = teff[regime]
        f[f"med_T_eff_min_{regime}"] = T.min(axis=1)
        f[f"med_T_eff_top3_{regime}"] = T.apply(lambda r: r.nsmallest(3).mean(), axis=1)
    # 加权（5/7, 2/7）后的综合 T_eff_min
    f["med_T_eff"] = 5 / 7 * f["med_T_eff_min_wd"] + 2 / 7 * f["med_T_eff_min_we"]

    # ΔC：外卖总费用 − 最近3食堂人均价（外卖餐费≈食堂价×1.4 假设 + 片区配送费）
    d = delivery.set_index("area")
    top3_price = teff["wd"].apply(
        lambda r: price_by_area.reindex(r.nsmallest(3).index).mean(), axis=1)
    fee = f["dorm_area"].map(d["delivery_fee"]).fillna(5.0)
    f["med_deltaC"] = (top3_price * 1.4 + fee) - top3_price        # 简化：对比同一基准价
    # π_i：相对价格敏感（中位月开销/个人开销；β_C 基准在 logit_layer）
    med_spend = f["spend"].median()
    f["med_pi"] = med_spend / f["spend"]
    # τ_i 标准化
    tol = f["delivery_tol"]
    f["med_tau"] = (tol - tol.mean()) / tol.std()
    return f


def prescreen(f: pd.DataFrame) -> pd.DataFrame:
    """先验筛除（DESIGN 1.9 第一步）：删运营商组、mode 中与时间成本无关模式。"""
    drop = [c for c in f.columns if c.startswith("carrier") or c == "n_carrier"]
    for a in ("shop", "med", "study", "exercise"):
        for k in ("打车", "公交车", "地铁"):
            drop.append(f"mode_{k}_{a}")
    return f.drop(columns=drop)


def to_matrix(f: pd.DataFrame, feature_cols: list[str] | None = None) -> pd.DataFrame:
    """数值矩阵化。feature_cols=None → 除非数值 helper 列外全取。"""
    drop = {"dorm_area", "dorm_key", "q7_raw", "q8_raw"}
    if feature_cols is not None:
        cols = [c for c in feature_cols if c in f.columns]
    else:
        cols = [c for c in f.columns if c not in drop and pd.api.types.is_numeric_dtype(f[c])]
    X = f[cols].astype(float)
    return X.replace([np.inf, -np.inf], np.nan)


def extract_labels(df: pd.DataFrame) -> pd.DataFrame:
    g = question_columns(df.columns)
    out = pd.DataFrame(index=df.index)
    for key, q in {"q55": 55, "q60": 60}.items():
        c = qcol(g, q)
        raw = df[c].map(clean_text) if c is not None else pd.Series(np.nan, index=df.index)
        out[key] = raw
        out[key + "_ord"] = raw.map({v: i for i, v in enumerate(FREQ_ORDER)})
    return out


def load_external():
    from paths import EXT
    # 数据统一来自 paths.EXT：包内 aum_v3/external/ 优先，缺失时回落 aum_campus/external/
    canteens = pd.read_csv(EXT / "canteens.csv")
    delivery = pd.read_csv(EXT / "delivery.csv")
    return canteens, delivery
