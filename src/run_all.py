# -*- coding: utf-8 -*-
"""aum_v3 一键全链路（DESIGN 第 8 节）。

顺序：prep → 特征筛查 → 三组校验 → logit 层现状校准 → 聚合基准 → 方案推演 → 产物落盘。
用法：python run_all.py [--skip-screen]
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import RAW, EXT, OUT, ORDER_VALS, N_TARGET, MEALS_PER_WEEK  # noqa: E402
import prep  # noqa: E402
import mobility  # noqa: E402
import models  # noqa: E402
import distance_response as dr  # noqa: E402
from logit_layer import Beta, ChoiceModel  # noqa: E402
from aggregate import aggregate  # noqa: E402
import scenarios  # noqa: E402

OUT.mkdir(exist_ok=True)


def main(skip_screen: bool = False):
    print("== 1. 读取数据与表征 ==")
    raw = pd.read_excel(RAW)
    canteens, delivery = prep.load_external()
    can_names = list(canteens["name"])

    labels = prep.extract_labels(raw)
    f = prep.build_base_features(raw)

    # w_i（两 regime）
    f["w_wd"] = mobility.compute_w_i(f, "wd")
    f["w_we"] = mobility.compute_w_i(f, "we")

    print("== 2. T_eff 矩阵（mobility） ==")
    teff = mobility.build_teff(f, EXT, can_names)
    teff_wd, teff_we = teff["wd"], teff["we"]
    teff_home = teff["wd_home"]

    print("== 3. 中介变量 ==")
    f = prep.build_mediators(f, canteens, teff, delivery)
    f = prep.prescreen(f)

    # 模型矩阵（先验筛后）
    X = prep.to_matrix(f)
    y = labels["q55_ord"]
    valid = y.notna()
    Xv, yv, fv = X[valid], y[valid].astype(int), f[valid]
    groups = Xv["dept_group"]

    print(f"特征维度: {Xv.shape}")

    print("== 4. 特征筛查（数据驱动，置换重要性） ==")
    acc0, f10, _ = models.group_cv(Xv, yv, groups)
    print(f"筛查前 CV: acc {acc0:.4f} | macro-F1 {f10:.4f}")
    if skip_screen:
        final_cols = list(Xv.columns)
        screen_rep = pd.DataFrame()
    else:
        screen_rep, (acc0, f10) = models.screen_features(Xv, yv, groups)
        dropped = screen_rep[~screen_rep["keep"]]["feature"].tolist()
        final_cols = [c for c in Xv.columns if c not in dropped]
        Xv = Xv[final_cols]
        print(f"删除 {len(dropped)} 列，筛查后 CV: acc {acc0:.4f}")
        screen_rep.to_csv(OUT / "feature_screening.csv", index=False, encoding="utf-8-sig")
    pd.Series(final_cols).to_csv(OUT / "features_final.txt", index=False, header=False, encoding="utf-8")

    print("== 5. 数据校验（距离梯度分层 + τ 交互） ==")
    checks = dr.run_checks(f, labels["q55_ord"])
    Path(OUT / "distance_response_report.md").write_text(
        dr.format_report(checks), encoding="utf-8")
    slopes = checks["斜率"]
    print("无车组 β_T:", slopes["无车"]["beta_T"], "p=", slopes["无车"]["p"])

    print("== 6. 数据驱动倾向分（全量拟合） ==")
    m_full = models.Ensemble().fit(Xv, yv)
    prob_matrix = m_full.predict_proba(Xv)

    print("== 7. 现状校准（a0） ==")
    observed_freq = prob_matrix @ np.asarray(ORDER_VALS)
    observed_p = float(observed_freq.mean() / MEALS_PER_WEEK)
    cm = ChoiceModel(f.loc[valid], prob_matrix,
                     {"wd": teff_wd.loc[valid], "wd_home": teff_home.loc[valid], "we": teff_we.loc[valid]},
                     canteens)
    beta = Beta(s_T=0.60, wtp_q=1.5)
    a0 = cm.calibrate_a0(observed_p, beta)
    beta.a0 = a0
    p_del_base, share_base = cm.combined(beta)
    print(f"观测外卖比例(推算): {observed_p*100:.2f}% | 校准 a0={a0:.2f}")
    print(f"模型 P(外卖) 均值: {p_del_base.mean()*100:.2f}% | 偏差 {(p_del_base.mean()-observed_p)*100:+.2f}pp")
    share_mean = share_base.mean().sort_values(ascending=False)
    print("食堂份额 top3:", list(share_mean.head(3).index))

    print("== 8. 基准聚合 ==")
    base_agg = aggregate(p_del_base, share_base, fv, canteens, N_TARGET)
    print(f"基准外卖比例: {base_agg['delivery_share']*100:.2f}%")

    print("== 9. 方案推演（Plan1–4） ==")
    dorm_coords = pd.read_csv(EXT / "dorms_poi.csv").set_index("label").rename(
        columns={"lon_wgs": "lon", "lat_wgs": "lat"})[["lat", "lon"]]
    results, base_agg, summary_df = scenarios.run_plans(
        fv, prob_matrix,
        {"wd": teff_wd.loc[valid], "wd_home": teff_home.loc[valid], "we": teff_we.loc[valid]},
        canteens, dorm_coords, beta, N_TARGET)
    summary_df.to_csv(OUT / "plan_summary.csv", index=False, encoding="utf-8-sig")
    for name, r in results.items():
        if r.get("table") is not None:
            r["table"].to_csv(OUT / f"compare_{name.split()[0].replace('Plan','plan')}.csv",
                              index=False, encoding="utf-8-sig")
            print(r["summary"])
    print(summary_df.to_string(index=False))

    print("== 10. β_T 敏感性 ==")
    sens_rows = []
    canteens_p3, twd3, twe3 = scenarios.add_south_canteen(
        teff_wd.loc[valid], teff_we.loc[valid], canteens, dorm_coords, fv["dorm_key"])
    for s_T in (0.3, 0.45, 0.6):
        b = Beta(s_T=s_T, wtp_q=1.5)
        a0_s = cm.calibrate_a0(observed_p, b)
        b.a0 = a0_s
        base_s = aggregate(*cm.combined(b), fv, canteens, N_TARGET)["delivery_share"]
        sens_rows.append({"s_T": s_T, "方案": "基准", "外卖比例%": round(base_s * 100, 2)})
        regime_dict = {"wd": teff_wd.loc[valid], "wd_home": teff_home.loc[valid], "we": teff_we.loc[valid]}
        can1 = scenarios.canteens_variant(canteens, **{"观畴园": {"windows": 18}})
        can2 = scenarios.canteens_variant(canteens, **{"紫荆园": {"windows": 19}})
        p1 = aggregate(*ChoiceModel(fv, prob_matrix, regime_dict, can1).combined(b), fv, can1, N_TARGET)["delivery_share"]
        p2 = aggregate(*ChoiceModel(fv, prob_matrix, regime_dict, can2).combined(b), fv, can2, N_TARGET)["delivery_share"]
        p3 = aggregate(*ChoiceModel(fv, prob_matrix, {"wd": twd3, "wd_home": teff_home.loc[valid], "we": twe3}, canteens_p3).combined(b),
                       fv, canteens_p3, N_TARGET)["delivery_share"]
        sens_rows.append({"s_T": s_T, "方案": "Plan1", "外卖比例%": round(p1 * 100, 2)})
        sens_rows.append({"s_T": s_T, "方案": "Plan2", "外卖比例%": round(p2 * 100, 2)})
        sens_rows.append({"s_T": s_T, "方案": "Plan3", "外卖比例%": round(p3 * 100, 2)})
    sens = pd.DataFrame(sens_rows)
    sens["较基准pp"] = sens.groupby("s_T")["外卖比例%"].transform(
        lambda s: (s - s.iloc[0]).round(2))
    sens.to_csv(OUT / "sensitivity.csv", index=False, encoding="utf-8-sig")
    print(sens.to_string(index=False))

    print("\n== 产物 ==")
    for p in sorted(OUT.glob("*")):
        if p.is_file():
            print(" -", p.name)


if __name__ == "__main__":
    main(skip_screen="--skip-screen" in sys.argv)
