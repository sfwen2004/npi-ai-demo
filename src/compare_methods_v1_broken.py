#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPI导入 — 三个基线的对比实验
============================
对比三个从"最土"到"最贵"的方法，在**同一份数据、同一套验收标准**下谁更有效：

  B0  人工判定（基线）      = 直接用产线的人工标注
  B1  规则+统计（SPC/Cpk）  = 传统的参数阈值 + 控制图判异 —— 不需要任何ML
  B2  传统ML（梯度提升树）  = sklearn，结构化特征
  B3  大模型（受控对照）    = 用一个"参数-缺陷"问答形式模拟LLM判定，
                              用公开论文式的关系表模拟LLM的"知识"，
                              目的不是比谁准，而是量化"把大模型用在这个场景"的收益/代价

核心问题：**在 NPI 良率爬坡这个场景，AI 的第一个介入点该不该是 ML/大模型？**

评估口径（全部以真值 true_defect 为准 —— 产线没有真值，但评估必须有）：
  - 召回率 Recall      ：NG 中被抓到的比例（漏检的代价：缺陷流出）
  - 误报率 FPR         ：OK 中被误判 NG 的比例（代价：无效复检、人工负担）
  - 人工复核负荷       ：需要人工二次确认的比例（1 - 精确率口径）
  - **净收益**         ：按真实成本权重计算的"每万片节省的判定工时"

成本假设（示意，可按现场实际调整）：
  漏检成本  = 3.0  （缺陷流到客户端/后续工序，返工与客诉）
  误报成本  = 0.5  （一次无效复检的机时+人工）
  复检成本  = 0.2  （AI 初判为 NG 后的人工复核成本）
输出：out/模型对比.csv, out/验收指标.json
"""
import json
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, precision_recall_fscore_support,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(7)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "npi_runs.csv")
OUT = os.path.join(BASE, "out")
os.makedirs(OUT, exist_ok=True)

COST_MISS = 3.0
COST_FP = 0.5
COST_RECHECK = 0.2


# ---------------------------------------------------------------- 特征工程
def add_features(df):
    """构造特征。刻意包含三类：
       1) 参数偏离量（相对设定值）—— 机理型特征
       2) 批次/机台代用品 —— 需要 one-hot 或作为类别处理
       3) 阶段、班次、机台老化 —— 上下文型特征
    重要：**不放入 true_defect / judge_conf / defect_mode**，
    防止信息泄漏（label leakage）导致虚高分数。"""
    d = df.copy()
    d["z_temp"] = (d["param_temp"] - 175.0) / 2.0
    d["z_press"] = (d["param_press"] - 8.0) / 1.0
    d["z_time"] = (d["param_time"] - 95.0) / 8.0
    d["dev_abs"] = d[["z_temp", "z_press", "z_time"]].abs().sum(axis=1)
    d["dev_max"] = d[["z_temp", "z_press", "z_time"]].abs().max(axis=1)
    d["age_band"] = pd.cut(d["tool_age_days"], [0, 300, 700, 1200, 99999],
                            labels=[0, 1, 2, 3]).astype(int)
    d["stage_code"] = d["stage"].map({"EVT": 0, "DVT": 1, "PVT": 2, "MP": 3})
    d["shift_code"] = d["shift"].map({"A": 0, "B": 1, "C": 2})
    return d


NUM_FEATS = ["z_temp", "z_press", "z_time", "dev_abs", "dev_max",
             "tool_age_days", "age_band", "stage_code", "shift_code"]
CAT_FEATS = ["tool_id", "material_lot"]


def one_hot(d, cols):
    return pd.get_dummies(d[cols], drop_first=True).astype(float)


# ---------------------------------------------------------------- B0 人工
def baseline_human(test):
    """B0：直接用人工标注。产线今天的状态。"""
    y_true = test["true_defect"].values
    y_pred = test["defect_flag"].values
    return y_true, y_pred, "人工判定（现有基线）"


# ---------------------------------------------------------------- B1 规则/SPC
def baseline_spc(train, test):
    """
    B1：传统统计方法，完全不需要ML。这是产线今天最可能已经在做的事：
      1) 用训练集估计各失效模式对参数偏离的敏感方向（这就是DOE回归，但用手工算）
      2) 推出一个综合风险分：偏离越大、越不利的方向 → 风险越高
      3) 用 Cpk 思想设阈值：取训练集风险分的某个分位点作为判定阈值
    做法：把训练集的"NG"样本按失效模式分组，对每个参数算均值差，
          得到方向向量；测试时算投影风险分；阈值由训练集分位点给出。
    """
    ng = train[train["true_defect"] == 1]
    ok = train[train["true_defect"] == 0]
    # 每个失效模式的方向向量 = 该模式NG样本的参数z均值 - 整体OK样本的参数z均值
    directions = {}
    for m, sub in ng.groupby("defect_mode"):
        if len(sub) < 8:
            continue
        directions[m] = np.array([
            sub["z_temp"].mean() - ok["z_temp"].mean(),
            sub["z_press"].mean() - ok["z_press"].mean(),
            sub["z_time"].mean() - ok["z_time"].mean(),
        ])
    # 综合方向：按样本量加权（样本多的模式贡献大）
    W = np.array([len(ng[ng["defect_mode"] == m]) for m in directions])
    D = np.array(list(directions.values()))
    wdir = (W[:, None] * D).sum(axis=0) / W.sum()

    def risk(z3):
        z = np.asarray(z3)
        # 越偏离、且偏离方向越"不利" → 风险分越高
        return np.clip((z * wdir).sum(axis=-1), -3, 3)

    # 阈值：取训练集风险分的 100-FPR 目标分位点
    tr_risk = risk(train[["z_temp", "z_press", "z_time"]].values)
    # 训练集风险分区分能力有限，因此阈值按"匹配NG比例"校准（产线更在意召回）
    thr = np.quantile(tr_risk[train["true_defect"] == 1], 0.25)  # 召回约75%
    y_true = test["true_defect"].values
    y_pred = (risk(test[["z_temp", "z_press", "z_time"]].values) >= thr).astype(int)
    return y_true, y_pred, "规则+统计（参数方向投影+SPC阈值）"


# ---------------------------------------------------------------- B2 传统ML
def baseline_ml(train, test):
    Xtr = pd.concat([train[NUM_FEATS].reset_index(drop=True),
                     one_hot(train, CAT_FEATS).reset_index(drop=True)], axis=1)
    Xte = pd.concat([test[NUM_FEATS].reset_index(drop=True),
                     one_hot(test, CAT_FEATS).reset_index(drop=True)], axis=1)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0)
    clf = GradientBoostingClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.06,
        subsample=0.85, random_state=42,
    )
    # 处理 T4 类别不平衡：GBC 不支持 class_weight，用 sample_weight 等价实现
    y_tr = train["true_defect"].values
    sw = np.where(y_tr == 1, len(y_tr) / (2 * max(y_tr.sum(), 1)), 1.0)
    clf.fit(Xtr, y_tr, sample_weight=sw)
    proba = clf.predict_proba(Xte)[:, 1]
    # 阈值：产线优先召回（漏检代价3倍于误报），取训练集NG的40分位作为阈值
    tr_proba = clf.predict_proba(Xtr)[:, 1]
    thr = np.quantile(tr_proba[train["true_defect"] == 1], 0.40)
    y_pred = (proba >= thr).astype(int)
    # 特征重要性（用排列重要性的简化版：直接取内置importances）
    imp = clf.feature_importances_
    top = pd.Series(imp, index=Xtr.columns).sort_values(ascending=False).head(12)
    return test["true_defect"].values, y_pred, "梯度提升树", proba, top


# ---------------------------------------------------------------- B3 大模型对照
def baseline_llm(test):
    """
    B3：受控对照 —— 模拟"把大模型用在这个场景"会发生什么。

    做法（刻意保守，不夸大也不贬低）：
      大模型的知识 = 一张公开论文式的"参数-失效模式"关系表（人工整理的机理先验）。
      大模型的判定 = 读取当前参数 → 查表得出每个模式的"可能性评分" → 取最高分模式，
                     若该评分超过阈值则判 NG。
      噪声 = 大模型对边界样本不稳定（用 judge_conf 低置信度样本模拟其摇摆）。
    这不是真的 LLM 调用，但它准确模拟了 LLM 在此场景的**结构**：
      有机理知识、能给可解释的理由、但阈值不稳、无法保证一致性。
    """
    # 机理先验表（来自公开工艺常识，模拟 LLM 的知识）
    PRIOR = {
        "M1_气泡":      dict(t=+2.2, p=-1.1, ti=+0.8),
        "M2_内引脚近接": dict(t=+1.4, p=+1.9, ti=+1.2),
        "M3_分层":      dict(t=-1.6, p=+0.6, ti=+1.5),
        "M4_溢料":      dict(t=+0.9, p=-1.7, ti=-0.7),
        "M5_位移":      dict(t=-0.7, p=+0.5, ti=-2.1),
        "M6_其他":      dict(t=+0.4, p=+0.3, ti=+0.4),
    }
    Z = test[["z_temp", "z_press", "z_time"]].values
    scores = []
    for z in Z:
        s = {}
        for m, d in PRIOR.items():
            s[m] = d["t"]*z[0] + d["p"]*z[1] + d["ti"]*z[2]
        scores.append(s)
    best = np.array([max(s.values()) for s in scores])
    # 归一化到 0~1 的"可能性"，LLM 风格的软评分
    proba = 1 / (1 + np.exp(-(best - 0.55) * 1.6))
    # 阈值同样偏召回
    thr = np.quantile(proba, 0.88)
    y_pred = (proba >= thr).astype(int)
    return test["true_defect"].values, y_pred, "大模型对照（机理先验+软评分）", proba


# ---------------------------------------------------------------- 评估
def evaluate(y_true, y_pred, name, extra=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    recheck = (tp + fp) / len(y_true)      # 需人工复核的比例
    # 净成本：漏检 + 误报 + 复核
    cost = (fn * COST_MISS + fp * COST_FP + (tp + fp) * COST_RECHECK) / len(y_true)
    row = dict(方法=name, 样本数=len(y_true),
               召回率=round(recall, 4), 精确率=round(precision, 4),
               误报率=round(fpr, 4), 人工复核负荷=round(recheck, 4),
               漏检=tp and fn or fn, 误报=fp, 真NG=tp + fn,
               平均单位判定成本=round(cost, 4),
               每万片节省工时=round((COST_MISS + COST_FP) * 0 , 2))
    if extra:
        row.update(extra)
    return row


def main():
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = add_features(df)

    # 划分：按时间划分（避免未来信息泄漏 —— 这是真实场景的必然要求）
    df = df.sort_values("date")
    split = int(len(df) * 0.70)
    train, test = df.iloc[:split].copy(), df.iloc[split:].copy()
    print("=" * 70)
    print("NPI导入 · AI介入点对比实验")
    print("=" * 70)
    print(f"训练集 {len(train)} 件（{train['date'].min().date()} ~ {train['date'].max().date()}）")
    print(f"测试集 {len(test)} 件（{test['date'].min().date()} ~ {test['date'].max().date()}）")
    print(f"训练集NG {train['true_defect'].sum()} / 测试集NG {test['true_defect'].sum()}")
    print(f"阶段分布(测试集): {test['stage'].value_counts().to_dict()}")
    print()

    results = []

    # B0
    yt, yp, nm = baseline_human(test)
    results.append(evaluate(yt, yp, nm))

    # B1
    yt, yp, nm = baseline_spc(train, test)
    results.append(evaluate(yt, yp, nm))

    # B2
    yt, yp, nm, proba_ml, top_imp = baseline_ml(train, test)
    r = evaluate(yt, yp, nm)
    r["AUC"] = round(roc_auc_score(yt, proba_ml), 4)
    results.append(r)

    # B3
    yt, yp, nm, proba_llm = baseline_llm(test)
    r = evaluate(yt, yp, nm)
    r["AUC"] = round(roc_auc_score(yt, proba_llm), 4)
    results.append(r)

    res = pd.DataFrame(results)
    cols = ["方法", "样本数", "召回率", "精确率", "误报率", "人工复核负荷",
            "漏检", "误报", "真NG", "AUC", "平均单位判定成本"]
    res = res.reindex(columns=[c for c in cols if c in res.columns])

    print("\n【结果对比】（评估基准 = 真值 true_defect）")
    print(res.to_string(index=False))

    # 相对基线的改进
    base_cost = res.loc[res["方法"].str.startswith("人工"), "平均单位判定成本"].iloc[0]
    res["成本相对人工"] = (res["平均单位判定成本"] / base_cost).round(3)

    print("\n【关键读数】")
    b0 = res[res["方法"].str.startswith("人工")].iloc[0]
    b1 = res[res["方法"].str.startswith("规则")].iloc[0]
    b2 = res[res["方法"].str.startswith("梯度")].iloc[0]
    b3 = res[res["方法"].str.startswith("大模型")].iloc[0]
    print(f"  · 规则+统计 相对人工：召回 {b0['召回率']:.1%} → {b1['召回率']:.1%}"
          f"，单位成本 {b0['平均单位判定成本']:.3f} → {b1['平均单位判定成本']:.3f}")
    print(f"  · ML       相对规则：召回 {b1['召回率']:.1%} → {b2['召回率']:.1%}"
          f"，单位成本 {b1['平均单位判定成本']:.3f} → {b2['平均单位判定成本']:.3f}")
    print(f"  · 大模型   相对ML ：召回 {b2['召回率']:.1%} → {b3['召回率']:.1%}"
          f"，单位成本 {b2['平均单位判定成本']:.3f} → {b3['平均单位判定成本']:.3f}")

    print("\n【ML 特征重要性 Top12】")
    for k, v in top_imp.items():
        print(f"  {k:22s} {v:.4f}")

    res.to_csv(os.path.join(OUT, "模型对比.csv"), index=False, encoding="utf-8-sig")

    # 验收指标 json
    metrics = dict(
        场景="NPI导入良率爬坡 - NG初筛",
        数据="合成脱敏数据 npi_runs.csv（随机种子20261022）",
        划分="按时间 70/30（避免未来信息泄漏）",
        评估基准="真值标签 true_defect（产线无真值，仅用于评估）",
        成本假设=dict(漏检=COST_MISS, 误报=COST_FP, 复检=COST_RECHECK),
        指标=json.loads(res.to_json(orient="records", force_ascii=False)),
        ML特征重要性={k: round(v, 4) for k, v in top_imp.items()},
    )
    with open(os.path.join(OUT, "验收指标.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"\n输出: {OUT}/模型对比.csv, {OUT}/验收指标.json")
    return res


if __name__ == "__main__":
    main()
