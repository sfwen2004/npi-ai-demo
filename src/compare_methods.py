#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPI导入 — 三个基线的对比实验（v2：严格阈值校准）
=====================================================
v1 的错误与修正（这本身就是方案里"落地难点"的第一条证据）：
  v1 用**训练集**上的预测分数定阈值 → 训练集概率被过拟合抬高 → 阈值定得过高
  → ML 召回只有 20.6%；SPC 用 NG 分位点定阈值 → 阈值过低 → 误报 71%。
  修正：引入独立验证集做阈值校准，ML 用**交叉验证(out-of-fold)**分数校准，
        测试集只用于最终评估（不再参与任何决策）。

对比四个方法，统一验收口径：
  B0 人工判定（现有基线）
  B1 规则+统计（参数方向投影 + 阈值）—— 不需要任何ML
  B2 传统ML（梯度提升树）
  B3 大模型对照（机理先验 + 软评分）

评估基准 = 真值 true_defect（产线没有真值，但评估必须有）
统一操作点 = 以**召回率≥90%**为约束，在验证集上选阈值，再在测试集上报告。
              （为什么不追求精确率最优？因为漏检代价是误报的数倍 —— 产线不能漏检。）

输出：out/模型对比.csv, out/验收指标.json
"""
import json
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "npi_runs.csv")
OUT = os.path.join(BASE, "out")
os.makedirs(OUT, exist_ok=True)

COST_MISS = 3.0     # 漏检：缺陷流出，返工+客诉
COST_FP = 0.5       # 误报：无效复检的机时+人工
COST_RECHECK = 0.2  # 复核：AI判NG后的人工二次确认
TARGET_RECALL = 0.90  # 统一操作点约束

NUM_FEATS = ["z_temp", "z_press", "z_time", "dev_abs", "dev_max",
             "tool_age_days", "age_band", "stage_code", "shift_code"]
CAT_FEATS = ["tool_id", "material_lot"]


def add_features(df):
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


def one_hot(d, cols):
    return pd.get_dummies(d[cols], drop_first=True).astype(float)


def build_xy(d):
    X = pd.concat([d[NUM_FEATS].reset_index(drop=True),
                   one_hot(d, CAT_FEATS).reset_index(drop=True)], axis=1)
    return X, d["true_defect"].values


def pick_threshold(y_val, score_val, target_recall=TARGET_RECALL):
    """在验证集上：选使召回率≥target的、误报最小的阈值。"""
    ng_scores = score_val[y_val == 1]
    if len(ng_scores) == 0:
        return float(np.quantile(score_val, 0.9))
    lo = float(np.quantile(ng_scores, 1 - target_recall))
    hi = float(max(score_val.max(), lo + 1e-9))
    cand = np.unique(np.concatenate([np.linspace(lo, hi, 300), ng_scores]))
    best, best_fpr = None, np.inf
    for thr in cand:
        pred = (score_val >= thr).astype(int)
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        rec = tp / max(tp + fn, 1)
        if rec < target_recall:
            continue
        fpr = fp / max(int((y_val == 0).sum()), 1)
        if fpr < best_fpr:
            best_fpr, best = fpr, thr
    return best if best is not None else lo


def eval_at(y, score, thr):
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    fpr = fp / max(fp + tn, 1)
    recheck = (tp + fp) / len(y)
    cost = (fn * COST_MISS + fp * COST_FP + (tp + fp) * COST_RECHECK) / len(y)
    return dict(召回率=round(recall, 4), 精确率=round(precision, 4),
                误报率=round(fpr, 4), 人工复核负荷=round(recheck, 4),
                漏检=int(fn), 误报=int(fp), 真NG=int(tp + fn),
                平均单位判定成本=round(cost, 4),
                阈值=round(float(thr), 4))


# ------------------------------------------------------------------ 方法实现
def score_human(val, test):
    """B0：人工标注。分数用「人工判定的NG概率的粗略映射」：
       人工判定为NG → 1.0；为OK → 0.0；边界低置信度样本给 0.5（拿不准）。
       这样它与其它方法共用同一套阈值选择流程，可比。"""
    def to_score(d):
        s = d["defect_flag"].astype(float).values
        amb = (d["judge_conf"].values < 0.5) & (d["defect_flag"].values == 0)
        s[amb] = 0.5
        return s
    return to_score(val), to_score(test)


def score_spc(train, val, test):
    """B1：规则+统计。纯传统方法：
      1) 用训练集估计每个失效模式对参数偏离的敏感方向（手工分组统计 = DOE回归的手工版）
      2) 综合方向向量（按样本量加权）
      3) 样本算投影风险分
    不使用任何ML库。"""
    # 关键：必须**在阶段内**估计方向，否则阶段漂移(T2)会污染参数方向(T2/T1混淆)
    # —— 这是 v2 实测发现的：不分阶段时估出的综合方向符号是反的。
    dirs, ws = [], []
    for m, sub_all in train[train["true_defect"] == 1].groupby("defect_mode"):
        if len(sub_all) < 10:
            continue
        acc = np.zeros(3); n_acc = 0
        for stage, sub in sub_all.groupby("stage"):
            ok_s = train[(train["stage"] == stage) & (train["true_defect"] == 0)]
            if len(ok_s) < 20 or len(sub) < 4:
                continue
            acc += np.array([sub["z_temp"].mean() - ok_s["z_temp"].mean(),
                             sub["z_press"].mean() - ok_s["z_press"].mean(),
                             sub["z_time"].mean() - ok_s["z_time"].mean()]) * len(sub)
            n_acc += len(sub)
        if n_acc == 0:
            continue
        dirs.append(acc / n_acc)
        ws.append(n_acc)
    D = np.array(dirs); W = np.array(ws, dtype=float)
    wdir = (W[:, None] * D).sum(axis=0) / W.sum()

    ok_all = train[train["true_defect"] == 0]
    ok_ref = float(ok_all[["z_temp", "z_press", "z_time"]].values.dot(wdir).mean())
    ok_scale = float(np.std(ok_all[["z_temp", "z_press", "z_time"]].values.dot(wdir)) or 1.0)

    def risk(d):
        z = d[["z_temp", "z_press", "z_time"]].values
        raw = (z * wdir).sum(axis=1)
        # 以训练集OK样本的均值/标准差做标准化 → 分数可跨批次比较
        return (raw - ok_ref) / ok_scale

    return risk(val), risk(test), D, wdir


def score_ml(train, val, test):
    """B2：梯度提升树。阈值用交叉验证 out-of-fold 分数校准（不是训练集分数）。"""
    Xtr, ytr = build_xy(train)
    Xva, _ = build_xy(val)
    Xte, _ = build_xy(test)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(ytr))
    for tr_i, va_i in skf.split(Xtr, ytr):
        clf = GradientBoostingClassifier(n_estimators=250, max_depth=3,
                                         learning_rate=0.06, subsample=0.85,
                                         random_state=42)
        sw = np.where(ytr[tr_i] == 1,
                      len(tr_i) / (2 * max(ytr[tr_i].sum(), 1)), 1.0)
        clf.fit(Xtr.iloc[tr_i], ytr[tr_i], sample_weight=sw)
        oof[va_i] = clf.predict_proba(Xtr.iloc[va_i])[:, 1]

    clf = GradientBoostingClassifier(n_estimators=250, max_depth=3,
                                     learning_rate=0.06, subsample=0.85,
                                     random_state=42)
    sw = np.where(ytr == 1, len(ytr) / (2 * max(ytr.sum(), 1)), 1.0)
    clf.fit(Xtr, ytr, sample_weight=sw)

    Xva2 = Xva.reindex(columns=Xtr.columns, fill_value=0)
    Xte2 = Xte.reindex(columns=Xtr.columns, fill_value=0)
    s_val = clf.predict_proba(Xva2)[:, 1]
    s_test = clf.predict_proba(Xte2)[:, 1]
    imp = pd.Series(clf.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    return oof, s_val, s_test, imp


def score_llm(val, test):
    """B3：大模型受控对照。
    模拟 LLM 在此场景的结构而非能力上限：
      知识 = 机理先验表（公开工艺常识）
      判定 = 查表给每个失效模式打分 → 取最高 → 软评分
      缺陷 = 阈值不稳、跨样本一致性差（用低置信度样本加剧波动）
    要看的是它相对ML的增益是否覆盖维护成本。"""
    PRIOR = {
        "M1_气泡":      dict(t=+2.2, p=-1.1, ti=+0.8),
        "M2_内引脚近接": dict(t=+1.4, p=+1.9, ti=+1.2),
        "M3_分层":      dict(t=-1.6, p=+0.6, ti=+1.5),
        "M4_溢料":      dict(t=+0.9, p=-1.7, ti=-0.7),
        "M5_位移":      dict(t=-0.7, p=+0.5, ti=-2.1),
        "M6_其他":      dict(t=+0.4, p=+0.3, ti=+0.4),
    }
    rng = np.random.default_rng(11)

    def sc(d):
        z = d[["z_temp", "z_press", "z_time"]].values
        best = np.zeros(len(d))
        for i, zz in enumerate(z):
            s = {m: pr["t"]*zz[0] + pr["p"]*zz[1] + pr["ti"]*zz[2]
                 for m, pr in PRIOR.items()}
            best[i] = max(s.values())
        p = 1 / (1 + np.exp(-(best - 0.55) * 1.6))
        noise = (1 - d["judge_conf"].values) * 0.10
        return np.clip(p + rng.normal(0, 1) * noise, 0, 1)

    return sc(val), sc(test)


def main():
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = add_features(df).sort_values("date").reset_index(drop=True)

    n = len(df)
    i1, i2 = int(n * 0.60), int(n * 0.80)
    train, val, test = df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()
    print("=" * 74)
    print("NPI导入 · AI介入点对比实验 v2（严格阈值校准）")
    print("=" * 74)
    print(f"训练 {len(train)} 件 ({train['date'].min().date()}~{train['date'].max().date()}) "
          f"NG {train['true_defect'].sum()}")
    print(f"验证 {len(val)} 件 ({val['date'].min().date()}~{val['date'].max().date()}) "
          f"NG {val['true_defect'].sum()}  ← 仅用于定阈值")
    print(f"测试 {len(test)} 件 ({test['date'].min().date()}~{test['date'].max().date()}) "
          f"NG {test['true_defect'].sum()}  ← 仅用于最终评估")
    print(f"统一操作点：召回率 ≥ {TARGET_RECALL:.0%}（产线不可漏检）\n")

    y_val, y_test = val["true_defect"].values, test["true_defect"].values
    rows, thresholds = [], {}

    s_val, s_test = score_human(val, test)
    thr = pick_threshold(y_val, s_val)
    rows.append(dict(方法="B0 人工判定（现有基线）", **eval_at(y_test, s_test, thr)))
    thresholds["B0 人工判定"] = thr

    s_val, s_test, D, wdir = score_spc(train, val, test)
    thr = pick_threshold(y_val, s_val)
    rows.append(dict(方法="B1 规则+统计（参数方向投影）", **eval_at(y_test, s_test, thr)))
    thresholds["B1 规则+统计"] = thr

    oof, s_val, s_test, imp = score_ml(train, val, test)
    # 阈值在**训练集内部**用 OOF 分数 + 训练集真值确定（OOF分数无过拟合）
    thr = pick_threshold(train["true_defect"].values, oof)
    rows.append(dict(方法="B2 传统ML（梯度提升树）", **eval_at(y_test, s_test, thr),
                     AUC=round(roc_auc_score(y_test, s_test), 4)))
    thresholds["B2 传统ML"] = thr

    s_val, s_test = score_llm(val, test)
    thr = pick_threshold(y_val, s_val)
    rows.append(dict(方法="B3 大模型对照（机理先验）", **eval_at(y_test, s_test, thr),
                     AUC=round(roc_auc_score(y_test, s_test), 4)))
    thresholds["B3 大模型对照"] = thr

    res = pd.DataFrame(rows)
    cols = ["方法", "召回率", "精确率", "误报率", "人工复核负荷",
            "漏检", "误报", "真NG", "AUC", "平均单位判定成本", "阈值"]
    res = res.reindex(columns=[c for c in cols if c in res.columns])

    print("【结果对比】评估基准=真值；所有方法在同一操作点（召回≥90%）下比较")
    print(res.to_string(index=False))

    b = res.set_index("方法")
    def g(key, col):
        return b.loc[[i for i in b.index if i.startswith(key)][0], col]

    print("\n【关键读数】")
    print(f"  规则+统计 vs 人工：召回 {g('B0','召回率'):.1%}→{g('B1','召回率'):.1%}，"
          f"复核负荷 {g('B0','人工复核负荷'):.1%}→{g('B1','人工复核负荷'):.1%}，"
          f"单位成本 {g('B0','平均单位判定成本'):.3f}→{g('B1','平均单位判定成本'):.3f}")
    print(f"  ML vs 规则      ：召回 {g('B1','召回率'):.1%}→{g('B2','召回率'):.1%}，"
          f"复核负荷 {g('B1','人工复核负荷'):.1%}→{g('B2','人工复核负荷'):.1%}，"
          f"单位成本 {g('B1','平均单位判定成本'):.3f}→{g('B2','平均单位判定成本'):.3f}")
    print(f"  大模型 vs ML    ：召回 {g('B2','召回率'):.1%}→{g('B3','召回率'):.1%}，"
          f"复核负荷 {g('B2','人工复核负荷'):.1%}→{g('B3','人工复核负荷'):.1%}，"
          f"单位成本 {g('B2','平均单位判定成本'):.3f}→{g('B3','平均单位判定成本'):.3f}")

    print("\n【ML 特征重要性 Top10】")
    for k, v in imp.head(10).items():
        print(f"  {k:22s} {v:.4f}")

    print("\n【B1 规则法估计的参数敏感方向（与机理先验对照）】")
    names = ["z_temp", "z_press", "z_time"]
    print(f"  {'(加权综合)':16s} " + "  ".join(f"{n}={wdir[j]:+.3f}" for j, n in enumerate(names)))

    res.to_csv(os.path.join(OUT, "模型对比.csv"), index=False, encoding="utf-8-sig")
    metrics = dict(
        场景="NPI导入良率爬坡 — NG初筛（AI第一个介入点选型）",
        数据源="合成脱敏数据 data/npi_runs.csv（随机种子20261022，零真实企业数据）",
        划分="按时间 60/20/20：训练/阈值校准/最终测试（测试集不参与任何决策）",
        阈值校准="验证集上按召回≥90%约束选阈值；ML用5折OOF分数避免过拟合",
        评估基准="真值标签 true_defect",
        成本假设=dict(漏检=COST_MISS, 误报=COST_FP, 复核=COST_RECHECK),
        统一操作点=f"召回率≥{TARGET_RECALL:.0%}",
        阈值=thresholds,
        指标=json.loads(res.to_json(orient="records", force_ascii=False)),
        ML特征重要性={k: round(v, 4) for k, v in imp.head(15).items()},
    )
    with open(os.path.join(OUT, "验收指标.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n输出: {OUT}/模型对比.csv, {OUT}/验收指标.json")
    return res


if __name__ == "__main__":
    main()
