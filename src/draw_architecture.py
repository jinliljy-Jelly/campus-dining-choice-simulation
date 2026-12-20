# -*- coding: utf-8 -*-
"""架构图：表征与因果逻辑（DESIGN 第 4 节可视化）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parents[1] / "out"
OUT.mkdir(exist_ok=True)

C_ENV = "#4472C4"; C_IND = "#70AD46"; C_MED = "#ED7D31"
C_CHOICE = "#5B9BD5"; C_OUT = "#7F7F7F"; C_THEORY = "#C00000"
C_MEASURED = "#404040"

fig, ax = plt.subplots(figsize=(16, 10.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, text, fc, fontsize=10.5, ec=None, bold=False, text_kw=None):
    b = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle="round,pad=0.4,rounding_size=1.2",
                       fc=fc, ec=ec or "#333333", lw=1.4, zorder=3)
    ax.add_patch(b)
    kw = dict(ha="center", va="center", fontsize=fontsize, zorder=4,
              fontweight="bold" if bold else "normal", linespacing=1.35)
    if text_kw:
        kw.update(text_kw)
    ax.text(x, y, text, **kw)
    return (x, y, w, h)


def edge(p1, p2, color=C_MEASURED, style="-", lw=1.8, label=None,
         lpos=0.5, loff=(0, 1.2), lsize=9.5, lcolor=None, rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16,
                        color=color, lw=lw, linestyle=style,
                        connectionstyle=f"arc3,rad={rad}", zorder=2)
    ax.add_patch(a)
    if label:
        mx = p1[0] + (p2[0] - p1[0]) * lpos
        my = p1[1] + (p2[1] - p1[1]) * lpos + loff[1]
        ax.text(mx, my, label, ha="center", fontsize=lsize,
                color=lcolor or color, zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))


# ================= 层标题 =================
ax.text(2, 95.5, "环境层（可干预）", fontsize=12, color=C_ENV, fontweight="bold")
ax.text(66, 95.5, "个体层（同人群对照，固定）", fontsize=12, color=C_IND, fontweight="bold")
ax.text(2, 66.5, "中介变量层（个体×方案）", fontsize=12, color=C_MED, fontweight="bold")
ax.text(2, 30.5, "选择层", fontsize=12, color=C_CHOICE, fontweight="bold")

# ================= 环境层 =================
env = box(14, 90, 24, 9.5, "干预 / 方案集（基准 Plan1–4）\n搬位置 · 扩容增窗口 · 调价 · 改口味", "#D9E2F3", ec=C_ENV, bold=True)
gdb = box(40, 90, 20, 9.5, "gdb 空间数据\n路网矩阵 · 食堂属性\n（WGS84 实测）", "#F2F2F2", ec="#808080", fontsize=9.5)

# ================= 个体层 =================
q = box(84, 90, 24, 9.5, "问卷 52 列\n（个人属性 · 时间预算\n送达容忍 Q65 · 月开销）", "#E2EFDA", ec=C_IND)
rep = box(84, 76, 22, 7.5, "44 维表征\n（特征筛查定稿）", "#E2EFDA", ec=C_IND)
ens = box(84, 63, 22, 7.5, "数据驱动集成模型\nHGB＋有序＋两阶段", "#E2EFDA", ec=C_IND)
pind = box(84, 50, 16, 6.5, "p_ind 外卖倾向分", "#E2EFDA", ec=C_IND, bold=True)

edge((84, 85.2), (84, 79.8))
edge((84, 72.2), (84, 66.8))
edge((84, 59.2), (84, 53.3))

# ================= 中介变量层 =================
teff = box(16, 60, 26, 10, "T_eff(i,k) 个体有效就餐时间\n= min_m[ d(i,k)/v_m ] + 排队 q(k)\n（交通方式调制 · 三就餐块）", "#FBE5D6", ec=C_MED, bold=True)
dc = box(47, 60, 20, 10, "ΔC(i) 价格差\n外卖费用 −\n最近3食堂人均价", "#FBE5D6", ec=C_MED)
ab = box(63, 60, 18, 10, "A_best 最优食堂评分\n（品质）\nτ_i / π_i 调制器", "#FBE5D6", ec=C_MED)

# 干预 → 中介（实测结构边）
edge((10, 85.2), (12, 65.4), label="改位置/距离矩阵重算", lpos=0.45, loff=(-14, 0), lsize=9)
edge((18, 85.2), (20, 65.4), label="扩容→窗口→排队q(k)", lpos=0.5, loff=(13.5, 0.4), lsize=9)
edge((26, 85.2), (44, 65.4), label="调价→ΔC", lpos=0.5, loff=(2, 2.2), lsize=9, rad=0.12)
edge((30, 85.2), (61, 65.4), label="改口味→评分", lpos=0.35, loff=(-4, 2.2), lsize=9, rad=0.15)
# 问卷 → T_eff（个体层输入：住宿/交通/活动时间）
edge((74, 85.2), (14, 65.4), color=C_IND, style="-", lw=1.8, rad=0.25,
     label="个体层输入Q6住宿端 · Q7/Q8模式集 · Q10/Q11 w_i", lpos=0.42, loff=(-2, -1.2), lsize=9)

# gdb → T_eff（实测）
edge((37, 85.2), (20, 65.4), color="#808080", style="--", lw=1.4, label="实测", lpos=0.4, loff=(-5.5, 0.6), lsize=8.5, rad=0.1)

# ================= 选择层 =================
choice = box(46, 34, 64, 13, 
    "选择方程（每个就餐事件）：\n"
    "logit P(外卖|i,块) = logit(p_raw,i) + a0\n"
    "     + s_T·T_min(i)  − s_C·π_i·ΔC(i)  + s_C·wtp_q·(A_best − q_del)\n"
    "食堂份额 = softmax_k( −s_T·T_eff(i,k) − 价格_k + wtp_q·评分_k )",
    "#DEEBF7", ec=C_CHOICE, fontsize=10.5)

# 中介 → 选择（三条理论边，红色）
edge((16, 54.9), (30, 40.6), color=C_THEORY, lw=2.6, label="理论边① 先验\ns_T=0.6元/分钟", lpos=0.5, loff=(-9.5, 0.8), lsize=9, rad=0.08)
edge((47, 54.9), (48, 40.6), color=C_THEORY, lw=2.6, label="理论边② 先验\ns_C=0.18/元", lpos=0.42, loff=(-10.5, -0.6), lsize=9, rad=-0.05)
edge((63, 54.9), (58, 40.6), color=C_THEORY, lw=2.6, label="理论边③ 先验\nwtp_q=1.5元/评分", lpos=0.45, loff=(10.5, 0.4), lsize=9, rad=-0.08)

# p_ind → 选择（数据边）
edge((84, 46.7), (72, 40.6), color=C_IND, lw=2.2, label="数据估计\n（倾向分，非因果边）", lpos=0.45, loff=(9.5, 0.2), lsize=9)

# 校准边
obs = box(9, 24, 15, 8, "观测校准\n外卖比例 26.10%\n→ a0 = −2.05", "#F2F2F2", ec="#808080", fontsize=9.5)
edge((16.5, 29.5), (15.5, 32), color="#808080", style="--", lw=1.4)

# ================= 输出层 =================
outm = box(34, 14, 26, 9, "三就餐块加权\n工作日午餐 5/14 · 工作日晚餐 5/14 · 休息日 4/14", "#F2F2F2", ec="#808080", fontsize=9.5)
out2 = box(66, 14, 30, 9, "全校聚合（扩样 5 万人）\n外卖比例 26.01% · 各食堂就餐人数\n容量负荷率 · 分区变化", "#EDEDED", ec="#404040", bold=True, fontsize=9.5)

edge((44, 27.4), (36, 18.6))
edge((34, 9.4), (60, 12.5))
edge((66, 9.4), (66, 9.3))
edge((66, 40.6), (56, 18.6), rad=0.0)

# 图例
lg = [("实测/数据边", C_MEASURED, "-"), ("理论先验边（敏感性检验）", C_THEORY, "-"),
      ("数据估计边（倾向分）", C_IND, "-"), ("假设/校准边", "#808080", "--")]
for i, (lab, c, st) in enumerate(lg):
    y = 4 - i * 0
    x0 = 6 + i * 23
    ax.annotate("", xy=(x0 + 3.2, 4.6), xytext=(x0, 4.6),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=2,
                                linestyle=st if st == "--" else "-"))
    ax.text(x0 + 3.8, 4.6, lab, fontsize=9.5, va="center")

plt.tight_layout()
plt.savefig(OUT / "architecture.png", dpi=160, bbox_inches="tight",
            facecolor="white")
print("saved:", OUT / "architecture.png")
