# -*- coding: utf-8 -*-
"""问卷重审特征 CV 验证（2026-12-10 特征实验，不改主管道）。

三阶段变体，全部用同一协议评估：StratifiedGroupKFold(5, seed=42)，groups=dept_group，
Ensemble 同 models.py。判定规则（预先定死）：5 折平均 acc 提升 >=0.3pp 且 >=4/5 折非负。

阶段 1 重编码：院系 one-hot / 本科研究生二分 / 性别 / log(spend) / Q7 其他车 /
          无车×距离 / 共享单车×片区 / 可支配时间+休闲占比
阶段 2 未利用信息+交互：出校哑变量 / 缺失标记 / q20q21 比值 / Q65 分箱 /
          宿舍×年级 / 4 个 delivery_tol 交互
阶段 3 OOF 堆叠：q60→q55、q55→q60（同一套折，无泄漏）

用法：python experiment_features.py [--phase 1|2|3|all]
产出：out/experiments.csv、out/experiment_report.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import RAW, EXT, OUT, ORDER_VALS  # noqa: E402
import prep  # noqa: E402
import mobility  # noqa: E402
import models  # noqa: E402

SEED = 42
N_SPLITS = 5
GAIN_PP = 0.3          # 采纳阈值：5 折平均 acc 提升
FOLD_WIN = 4           # 采纳阈值：>=4/5 折逐折非负
ACTS = ("shop", "med", "study", "exercise")


# ---- 数据装配（与 run_all 步骤 1-3 一致） ------------------------------------

def load_all():
    print("读取数据与表征……")
    raw = pd.read_excel(RAW)
    canteens, delivery = prep.load_external()
    can_names = list(canteens["name"])
    labels = prep.extract_labels(raw)
    f = prep.build_base_features(raw)
    f["w_wd"] = mobility.compute_w_i(f, "wd")
    f["w_we"] = mobility.compute_w_i(f, "we")
    teff = mobility.build_teff(f, EXT, can_names)
    f = prep.build_mediators(f, canteens, teff, delivery)
    f = prep.prescreen(f)
    return raw, f, labels


def fold_split(X, y, groups):
    """固定折划分（基线与所有变体、OOF 堆叠共用同一套折）。"""
    skf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return list(skf.split(X, y, groups))


def cv_eval(X, y, folds):
    """逐折 acc/F1（与 models.group_cv 同协议，但保留逐折明细）。"""
    accs, f1s = [], []
    for tr, te in folds:
        m = models.Ensemble().fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict_proba(X.iloc[te]).argmax(1)
        accs.append(accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred, average="macro", zero_division=0))
    return accs, f1s


def oof_exp_freq(X, y, folds):
    """给定折的 out-of-fold 期望周频率（无泄漏：测试折标签来自未见该行的模型）。"""
    oof = np.zeros(len(y))
    for tr, te in folds:
        m = models.Ensemble().fit(X.iloc[tr], y.iloc[tr])
        proba = m.predict_proba(X.iloc[te])
        oof[te] = proba @ np.asarray(ORDER_VALS)
    return oof


# ---- 变体定义（函数名即变体名；输入全量特征帧 fv 与基线矩阵 Xb） ---------------

def _add(Xb, fv, cols):
    """从全量特征帧追加列（缺失列报错，避免静默空列）。"""
    missing = [c for c in cols if c not in fv.columns]
    if missing:
        raise KeyError(f"特征帧缺列: {missing}")
    return pd.concat([Xb, fv[cols].astype(float)], axis=1)


# 阶段 1：重编码
def v_A0_full(Xb, fv):
    """恢复筛查删掉的 46 列（DESIGN 9.2 '筛查无损' 实为筛查前 CV，44 维真实基线 0.4640）。"""
    return prep.to_matrix(fv).reindex(Xb.index)

def v_A1_dept_onehot(Xb, fv):
    d = pd.get_dummies(fv["dept_group"].astype(int), prefix="dept").astype(float)
    drop = [c for c in ("dept_group",) if c in Xb.columns]
    return pd.concat([Xb.drop(columns=drop), d.reindex(Xb.index)], axis=1)

def v_A1b_ugrad(Xb, fv):
    return _add(Xb, fv.assign(is_undergrad=(fv["grade"] < 6).astype(float)), ["is_undergrad"])

def v_A2_gender(Xb, fv):
    return _add(Xb, fv, ["male", "female"])

def v_A3_log_spend(Xb, fv):
    return _add(Xb, fv.assign(log_spend=np.log1p(fv["spend"])), ["log_spend"])

def v_A4_q7_other(Xb, fv):
    other = fv["q7_raw"].str.contains("其他", regex=False).astype(float)
    return _add(Xb, fv.assign(q7_other=other), ["has_bike", "q7_other"])

def v_A4b_noveh_far(Xb, fv):
    v = fv["no_vehicle"] if "no_vehicle" in fv.columns else (fv["q7_raw"].str.strip() == "都没有").astype(float)
    col = (v * fv["med_T_eff"]).astype(float)
    return _add(Xb, fv.assign(noveh_far=col), ["noveh_far"])

def v_A5_sharebike_area(Xb, fv):
    col = (fv["share_bike"] * fv["dorm_area_code"]).astype(float)
    return _add(Xb, fv.assign(sharebike_area=col), ["share_bike", "sharebike_area"])

def v_A6_wdfree(Xb, fv):
    awake_wd = (24 - fv["wd_sleep"]).clip(lower=1)
    leisure_share = (fv["wd_leisure"] / awake_wd).astype(float)
    return _add(Xb, fv.assign(wd_leisure_share=leisure_share),
                ["wd_free", "we_free", "wd_leisure_share"])

# 阶段 2：未利用信息 + 交互
def v_B1_out_dummies(Xb, fv):
    cols = [f"out_{a}" for a in ACTS]
    data = fv.assign(**{c: (fv[f"q17_dur_{a}"] > 0).astype(float)
                        for c, a in zip(cols, ACTS)})
    return _add(Xb, data, cols)

def v_B2_missing_marks(Xb, fv):
    cols = [f"q17_miss_{a}" for a in ACTS]
    data = fv.assign(**{c: fv[f"q17_dur_{a}"].isna().astype(float)
                        for c, a in zip(cols, ACTS)})
    return _add(Xb, data, cols)

def v_B3_ratio(Xb, fv):
    cols = [f"time_ratio_{a}" for a in ACTS]
    ratio = lambda a: (fv[f"q20_time_{a}"] / fv[f"q21_maxtime_{a}"].replace(0, np.nan))
    data = fv.assign(**{c: ratio(a).astype(float) for c, a in zip(cols, ACTS)})
    return _add(Xb, data, cols)

def v_B4_tol_bins(Xb, fv):
    tol = fv["delivery_tol"]
    data = fv.assign(tol_le20=(tol <= 20).astype(float),
                     tol_20_40=((tol > 20) & (tol <= 40)).astype(float),
                     tol_gt40=(tol > 40).astype(float))
    return _add(Xb, data, ["tol_le20", "tol_20_40", "tol_gt40"])

def v_B5_dorm_grade(Xb, fv):
    col = (fv["dorm_area_code"] * fv["grade"]).astype(float)
    return _add(Xb, fv.assign(dorm_grade=col), ["dorm_grade"])

def v_I1_tol_offcampus(Xb, fv):
    return _add(Xb, fv.assign(i_tol_off=(fv["delivery_tol"] * fv["q13_offcampus"]).astype(float)),
                ["i_tol_off"])

def v_I2_tol_ebike(Xb, fv):
    return _add(Xb, fv.assign(i_tol_eb=(fv["delivery_tol"] * fv["has_ebike"]).astype(float)),
                ["i_tol_eb"])

def v_I3_committed_tol(Xb, fv):
    return _add(Xb, fv.assign(i_com_tol=(fv["wd_committed"] * fv["delivery_tol"]).astype(float)),
                ["i_com_tol"])

def v_I4_tolgaptol(Xb, fv):
    gap = fv[[f"tol_gap_{a}" for a in ACTS]].mean(axis=1)
    return _add(Xb, fv.assign(i_gap_tol=(gap * fv["delivery_tol"]).astype(float)),
                ["i_gap_tol"])


VARIANTS = {
    "1": [
        ("A0_恢复全量特征", v_A0_full),
        ("A1_院系onehot替换", v_A1_dept_onehot),
        ("A1b_本科研究生二分", v_A1b_ugrad),
        ("A2_性别重候选", v_A2_gender),
        ("A3_log开销", v_A3_log_spend),
        ("A4_Q7其他车+自行车", v_A4_q7_other),
        ("A4b_无车x距离", v_A4b_noveh_far),
        ("A5_共享单车x片区", v_A5_sharebike_area),
        ("A6_可支配时间+休闲占比", v_A6_wdfree),
    ],
    "2": [
        ("B1_出校哑变量", v_B1_out_dummies),
        ("B2_Q17缺失标记", v_B2_missing_marks),
        ("B3_时间比值", v_B3_ratio),
        ("B4_Q65分箱", v_B4_tol_bins),
        ("B5_宿舍x年级", v_B5_dorm_grade),
        ("I1_tolx校外依赖", v_I1_tol_offcampus),
        ("I2_tolx电动车", v_I2_tol_ebike),
        ("I3_忙碌xtol", v_I3_committed_tol),
        ("I4_tolgapxtol", v_I4_tolgaptol),
    ],
}


def run_matrix_phase(Xb, y, folds, variants, fv, rows, tag):
    for name, fn in variants:
        try:
            Xv = fn(Xb, fv)
        except KeyError as e:
            rows.append({"phase": tag, "variant": name, "acc_mean": np.nan,
                         "f1_mean": np.nan, "d_acc_pp": np.nan, "folds_win": 0,
                         "adopt": False, "note": str(e)})
            print(f"[{tag}] {name}: 缺列跳过 {e}")
            continue
        accs, f1s = cv_eval(Xv, y, folds)
        d = (np.mean(accs) - BASE_ACC) * 100
        diffs = [round((a - b) * 100, 2) for a, b in zip(accs, BASE_FOLDS)]
        win = int(np.sum([x >= 0 for x in diffs]))
        adopt = d >= GAIN_PP and win >= FOLD_WIN
        rows.append({"phase": tag, "variant": name,
                     "acc_mean": round(float(np.mean(accs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "d_acc_pp": round(float(d), 2),
                     "folds_win": f"{win}/{N_SPLITS}", "adopt": adopt,
                     "note": "逐折差pp:" + ",".join(map(str, diffs))})
        print(f"[{tag}] {name}: acc {np.mean(accs):.4f} ({d:+.2f}pp) 逐折差pp {diffs}"
              + ("  ★采纳" if adopt else ""))


def build_combined(fv):
    """阶段 4：A0 全量 + 全部采纳的重编码/交互列。"""
    X = prep.to_matrix(fv)
    acts = ACTS
    add = pd.DataFrame(index=fv.index)
    add = pd.concat([add, pd.get_dummies(fv["dept_group"].astype(int), prefix="dept").astype(float)], axis=1)
    v = fv["q7_raw"].str.strip() == "都没有"
    add["noveh_far"] = v.astype(float) * fv["med_T_eff"]
    add["sharebike_area"] = fv["share_bike"] * fv["dorm_area_code"]
    for a in acts:
        add[f"time_ratio_{a}"] = fv[f"q20_time_{a}"] / fv[f"q21_maxtime_{a}"].replace(0, np.nan)
    tol = fv["delivery_tol"]
    add["tol_le20"] = (tol <= 20).astype(float)
    add["tol_20_40"] = ((tol > 20) & (tol <= 40)).astype(float)
    add["tol_gt40"] = (tol > 40).astype(float)
    add["dorm_grade"] = fv["dorm_area_code"] * fv["grade"]
    add["i_tol_off"] = tol * fv["q13_offcampus"]
    add["i_tol_eb"] = tol * fv["has_ebike"]
    add["i_com_tol"] = fv["wd_committed"] * tol
    gap = fv[[f"tol_gap_{a}" for a in acts]].mean(axis=1)
    add["i_gap_tol"] = gap * tol
    return pd.concat([X, add], axis=1).replace([np.inf, -np.inf], np.nan)


def main(phase: str):
    raw, fv, labels = load_all()
    y55 = labels["q55_ord"]
    y60 = labels["q60_ord"]
    valid = y55.notna() & y60.notna()          # 堆叠需要两标签齐
    valid55 = y55.notna()

    final_cols = (OUT / "features_final.txt").read_text(encoding="utf-8").split()
    Xb = prep.to_matrix(fv, final_cols)
    groups = fv["dept_group"]
    Xb55, y55v, g55 = Xb[valid55], y55[valid55].astype(int), groups[valid55]
    folds55 = fold_split(Xb55, y55v, g55)
    folds60 = fold_split(Xb55, y60[valid55].astype(int), g55)   # q60 用同一套行/折（按 q60 分层）

    print("== 基线复现（44 维, q55） ==")
    global BASE_ACC, BASE_FOLDS
    BASE_FOLDS, BASE_F1 = cv_eval(Xb55, y55v, folds55)
    BASE_ACC = float(np.mean(BASE_FOLDS))
    print(f"基线 acc {BASE_ACC:.4f}（逐折 {[round(a,4) for a in BASE_FOLDS]}）")

    rows = [{"phase": "base", "variant": "44维基线", "acc_mean": round(BASE_ACC, 4),
             "f1_mean": round(float(np.mean(BASE_F1)), 4), "d_acc_pp": 0.0,
             "folds_win": f"{N_SPLITS}/{N_SPLITS}", "adopt": False, "note": ""}]
    fv55 = fv[valid55]

    if phase in ("1", "all"):
        print("\n== 阶段 1：重编码 ==")
        run_matrix_phase(Xb55, y55v, folds55, VARIANTS["1"], fv55, rows, "1")
    if phase in ("2", "all"):
        print("\n== 阶段 2：未利用信息+交互 ==")
        run_matrix_phase(Xb55, y55v, folds55, VARIANTS["2"], fv55, rows, "2")
    if phase in ("3", "all"):
        print("\n== 阶段 3：OOF 堆叠 ==")
        print("计算 q60 OOF 期望频率……")
        oof60 = oof_exp_freq(Xb55, y60[valid55].astype(int), folds60)
        X_s1 = Xb55.assign(q60_oof=oof60)
        accs, f1s = cv_eval(X_s1, y55v, folds55)
        d = (np.mean(accs) - BASE_ACC) * 100
        diffs = [round((a - b) * 100, 2) for a, b in zip(accs, BASE_FOLDS)]
        win = int(np.sum([x >= 0 for x in diffs]))
        rows.append({"phase": "3", "variant": "S1_q60OOF入q55",
                     "acc_mean": round(float(np.mean(accs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "d_acc_pp": round(float(d), 2),
                     "folds_win": f"{win}/{N_SPLITS}",
                     "adopt": d >= GAIN_PP and win >= FOLD_WIN,
                     "note": "逐折差pp:" + ",".join(map(str, diffs))})
        print(f"[3] S1_q60OOF入q55: acc {np.mean(accs):.4f} ({d:+.2f}pp) 逐折胜 {win}/{N_SPLITS}")

        print("计算 q55 OOF 期望频率……")
        oof55 = oof_exp_freq(Xb55, y55v, folds55)
        y60v = y60[valid55].astype(int)
        accs, f1s = cv_eval(Xb55.assign(q55_oof=oof55), y60v, folds60)
        base60, _ = cv_eval(Xb55, y60v, folds60)
        d60 = (np.mean(accs) - np.mean(base60)) * 100
        diffs60 = [round((a - b) * 100, 2) for a, b in zip(accs, base60)]
        win60 = int(np.sum([x >= 0 for x in diffs60]))
        rows.append({"phase": "3", "variant": "S2_q55OOF入q60",
                     "acc_mean": round(float(np.mean(accs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "d_acc_pp": round(float(d60), 2),
                     "folds_win": f"{win60}/{N_SPLITS}",
                     "adopt": d60 >= GAIN_PP and win60 >= FOLD_WIN,
                     "note": "对比基线为q60自身CV; 逐折差pp:" + ",".join(map(str, diffs60))})
        print(f"[3] S2_q55OOF入q60: acc {np.mean(accs):.4f} ({d60:+.2f}pp) 逐折胜 {win60}/{N_SPLITS}")

    if phase in ("4", "all"):
        print("\n== 阶段 4：组合验证（A0 全量 + 采纳项 + OOF 堆叠） ==")
        Xc = build_combined(fv55)
        accs, f1s = cv_eval(Xc, y55v, folds55)
        d = (np.mean(accs) - BASE_ACC) * 100
        diffs = [round((a - b) * 100, 2) for a, b in zip(accs, BASE_FOLDS)]
        win = int(np.sum([x >= 0 for x in diffs]))
        rows.append({"phase": "4", "variant": "C1_组合(无堆叠)",
                     "acc_mean": round(float(np.mean(accs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "d_acc_pp": round(float(d), 2),
                     "folds_win": f"{win}/{N_SPLITS}",
                     "adopt": d >= GAIN_PP and win >= FOLD_WIN,
                     "note": "逐折差pp:" + ",".join(map(str, diffs))})
        print(f"[4] C1_组合(无堆叠): acc {np.mean(accs):.4f} ({d:+.2f}pp) 逐折差pp {diffs}")

        oof60 = oof_exp_freq(Xc, y60[valid55].astype(int), folds60)
        accs, f1s = cv_eval(Xc.assign(q60_oof=oof60), y55v, folds55)
        d = (np.mean(accs) - BASE_ACC) * 100
        diffs = [round((a - b) * 100, 2) for a, b in zip(accs, BASE_FOLDS)]
        win = int(np.sum([x >= 0 for x in diffs]))
        rows.append({"phase": "4", "variant": "C2_组合+q60OOF",
                     "acc_mean": round(float(np.mean(accs)), 4),
                     "f1_mean": round(float(np.mean(f1s)), 4),
                     "d_acc_pp": round(float(d), 2),
                     "folds_win": f"{win}/{N_SPLITS}",
                     "adopt": d >= GAIN_PP and win >= FOLD_WIN,
                     "note": "逐折差pp:" + ",".join(map(str, diffs))})
        print(f"[4] C2_组合+q60OOF: acc {np.mean(accs):.4f} ({d:+.2f}pp) 逐折差pp {diffs}")

    res = pd.DataFrame(rows)
    csv = OUT / "experiments.csv"
    if csv.exists():                     # 按阶段累积，重跑同阶段则替换
        old = pd.read_csv(csv)
        old = old[old["phase"] != res["phase"].iloc[0]]
        res = pd.concat([old, res], ignore_index=True)
    res.to_csv(csv, index=False, encoding="utf-8-sig")
    print(f"\n已写 {OUT/'experiments.csv'}（{len(res)} 行）")


if __name__ == "__main__":
    ph = "all"
    if "--phase" in sys.argv:
        ph = sys.argv[sys.argv.index("--phase") + 1]
    main(ph)
