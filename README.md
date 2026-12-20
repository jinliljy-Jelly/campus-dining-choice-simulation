# aum_v3 README — 干预推演模型（期末项目）

> 与 `aum_campus/`（周赛打榜管道）相互独立。**本仓库仅含代码与产物，不含数据**：
> `external/`（食堂表、步行矩阵、宿舍 POI、配送参数）因含真实校园坐标与课程数据，
> 未随仓库发布，运行时自动回落到本地共享的 `aum_campus/external/`；
> 训练问卷 `Data_Out/Data_Out/Raw_Out.xlsx` 为外部输入（教师发放）。
> 设计文档见 `aum_v3/DESIGN.md`（表征/中介变量/假设表/校验协议）。

## 运行环境

- Python 3.14（Anaconda），依赖：pandas、numpy、scikit-learn、statsmodels、openpyxl
- 无需 GPU；全链路约 6–10 分钟（含特征筛查置换检验，可 `--skip-screen` 跳过）

## 文件用途

| 文件 | 内容 |
|---|---|
| `DESIGN.md` | 权威设计文档（表征清单/中介变量/假设表/校验协议/与 v2 差异） |
| `src/paths.py` | 路径与全局常量（扩样规模、每周餐次、档位周次数） |
| `src/schema.py` | 列名→题号解析（训练/预测统一，不按列位置） |
| `src/mobility.py` | 交通模式集×速度模型 → T_eff 矩阵；三个就餐块（工作日午餐 w_wd 混合位置 / 工作日晚餐纯宿舍 / 休息日 w_we） |
| `src/prep.py` | 95 维表征 + 3 中介变量（T_eff/ΔC/τ_i）+ 先验筛除；`features_final.txt` 定稿清单 |
| `src/models.py` | 集成基线（HGB+有序+两阶段）+ 置换重要性特征筛查 |
| `src/distance_response.py` | 数据校验①②：无车/有车分层距离梯度、τ×T_eff 交互 |
| `src/logit_layer.py` | 条件 Logit 选择层：P(外卖)=sigmoid(logit_raw + s_T·T_min − s_C·π·ΔC + s_C·wtp·(A_best−q_del) + a0)；食堂份额 softmax(V_k)；a0 现状校准 |
| `src/aggregate.py` | 扩样至全校 5 万人；外卖比例、各食堂单餐段人数、容量负荷率（座位×翻台率 2.0）、分区外卖份额 |
| `src/scenarios.py` | Plan1–4 推演 + β_T 敏感性 |
| `src/run_all.py` | 一键全链路 |
| `out/` | 全部产物（CSV/报告） |

## 执行步骤

```bash
python aum_v3/src/run_all.py              # 全链路（含特征筛查）
python aum_v3/src/run_all.py --skip-screen  # 跳过筛查（快速）
```

顺序：prep → 筛查 → 三组校验 → 倾向分 → a0 校准 → 基准聚合 → Plan1–4 → 敏感性。

## 关键参数（全部在 DESIGN.md 第 3 节申报）

- 速度表：walk 72 / bike 180 / ebike 250 m/min，非步行固定开销 2 min
- β：s_T=0.6 元/分钟（文献区间 [0.1,0.6] 上限，经 wtp/份额校准选定；敏感性 0.3–0.6）、s_C=0.18 元⁻¹（=时间价值 18 元/h）、wtp_q=1.5 元/评分分、q_del_est=3.8
- a0=-2.05：现状校准（模型聚合外卖比例 26.01% vs 观测推算 26.10%，偏差 -0.09pp）
- 活动→位置映射：学习/社工/实习→系馆片区；睡眠/家庭/休闲→宿舍；工作日晚餐→宿舍（常识假设）

## 复现所需外部文件

- `Data_Out/Data_Out/Raw_Out.xlsx`（训练问卷，教师发放）
- `aum_v3/external/walk_matrix.csv`（gdb 路网步行矩阵）、`canteens.csv`、`dorms_poi.csv`、`delivery.csv`（不随仓库发布）
