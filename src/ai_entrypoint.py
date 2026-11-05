#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPI导入 — AI介入点重构：把目标从「替代判定」改为「减少无效复核」
===================================================================
上一轮对比实验的结论（关键，反直觉但真实）：
  在"是否失效"这件事上，规则/ML/大模型 **全部不如人工判定**。
  原因：人工有参数之外的机理先验（能看出参数没记录但现场异常的东西）；
        AI 只能看到已结构化的字段，信号被数据质量吃掉。

  → 所以 AI 的第一个介入点 **不是"替代人做判定"**（那是错的承诺），
    而是 **"把人从 100% 全检里解放出来，只让人复核 AI 认为可疑的那部分"**。

本脚本验证这个重构后的介入点：
  场景：全检 100% → AI 预筛 → 人工只复核 AI 标记的可疑子集（而不是全部）
  验收标准（真正的产线口径）：
    1) 漏检率不劣于现有人工（**硬约束**）
    2) 人工复核工作量下降（**收益**）
    3) 复核子集里 NG 密度显著高于全检（**这才是AI的价值证明**）

附加：失效模式分类（AI 能做的第二件事）
  当 NG 真的发生时，AI 判断"是哪种失效模式"并给出参数证据，
  帮工程师从"看图找原因"变成"看方向定原因"。

输出：out/AI介入点验收.csv, out/失效模式分类指标.csv
"""
import json
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "npi_runs.csv")
OUT = os.path.join(BASE, "out")
os.makedirs(OUT, exist_ok=True)

TARGET_RECALL = 0.95   # AI预筛层的召回硬约束：比人工(87%)还高才敢用
COST_MISS = 3.0
COST_FP = 0.5
COST_RECHECK = 0.2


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


def build_xy(d):
    NUM = ["z_temp", "z_press", "z_time", "dev_abs", "dev_max",
           "tool_age_days", "age_band", "stage_code", "shift_code"]
    X = pd.concat([d[NUM].reset_index(drop=True),
                   pd.get_dummies(d[["tool_id", "material_lot"]],
                                  drop_first=True).astype(float).reset_index(drop=True)],
                  axis=1)
    return X, d["true_defect"].values


def pick_threshold(y, score, target=TARGET_RECALL):
    ng = score[y == 1]
    lo = float(np.quantile(ng, 1 - target))
    hi = float(max(score.max(), lo + 1e-9))
    cand = np.unique(np.concatenate([np.linspace(lo, hi, 400), ng]))
    best, best_fpr = None, np.inf
    for thr in cand:
        pred = (score >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        if tp / max(tp + fn, 1) < target:
            continue
        fpr = fp / max(int((y == 0).sum()), 1)
        if fpr < best_fpr:
            best_fpr, best = fpr, thr
    return best if best is not None else lo


def fit_ml(train, seed=42):
    X, y = build_xy(train)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        clf = GradientBoostingClassifier(n_estimators=250, max_depth=3,
                                         learning_rate=0.06, subsample=0.85,
                                         random_state=seed)
        sw = np.where(y[tr] == 1, len(tr) / (2 * max(y[tr].sum(), 1)), 1.0)
        clf.fit(X.iloc[tr], y[tr], sample_weight=sw)
        oof[va] = clf.predict_proba(X.iloc[va])[:, 1]
    clf = GradientBoostingClassifier(n_estimators=250, max_depth=3,
                                     learning_rate=0.06, subsample=0.85,
                                     random_state=seed)
    sw = np.where(y == 1, len(y) / (2 * max(y.sum(), 1)), 1.0)
    clf.fit(X, y, sample_weight=sw)
    return clf, oof, y


def main():
    df = pd.read_csv(DATA, parse_dates=["date"])
    df = add_features(df).sort_values("date").reset_index(drop=True)
    n = len(df)
    i1 = int(n * 0.70)
    train, test = df.iloc[:i1].copy(), df.iloc[i1:].copy()

    print("=" * 76)
    print("NPI导入 · AI介入点重构验证")
    print("  目标：AI 不替代判定，AI 减少无效复核")
    print("=" * 76)
    print(f"训练 {len(train)} 件 NG {train['true_defect'].sum()}｜"
          f"测试 {len(test)} 件 NG {test['true_defect'].sum()}\n")

    # ---------- 现有人工判定（基线） ----------
    human_pred = test["defect_flag"].values
    y = test["true_defect"].values
    tn, fp, fn, tp = confusion_matrix(y, human_pred, labels=[0, 1]).ravel()
    human_recall = tp / max(tp + fn, 1)
    human_fp = fp
    human_full_cost = (fn * COST_MISS + fp * COST_FP + len(test) * COST_RECHECK) / len(test)
    print(f"【现状·人工全检】")
    print(f"  漏检 {fn}｜召回 {human_recall:.1%}｜误报 {fp}｜"
          f"复核负荷 100%（{len(test)}片全检）｜单位成本 {human_full_cost:.4f}")

    # ---------- AI 预筛层 ----------
    clf, oof, ytr = fit_ml(train)
    thr = pick_threshold(ytr, oof)
    Xte, _ = build_xy(test)
    Xte = Xte.reindex(columns=build_xy(train)[0].columns, fill_value=0)
    score = clf.predict_proba(Xte)[:, 1]
    ai_flag = (score >= thr).astype(int)

    tn2, fp2, fn2, tp2 = confusion_matrix(y, ai_flag, labels=[0, 1]).ravel()
    ai_recall = tp2 / max(tp2 + fn2, 1)
    n_recheck = int(ai_flag.sum())
    ng_in_recheck = int(((ai_flag == 1) & (y == 1)).sum())
    ng_density = ng_in_recheck / max(n_recheck, 1)
    base_density = y.mean()

    # 真实产线口径：AI 标记的进复检；**AI 没标记但人判定为NG的，仍会被复检漏掉** →
    # 保守起见，把"人工判NG但AI未标记"也算入漏检（这正是AI的真实风险）
    missed = int(((ai_flag == 0) & (y == 1)).sum())
    # 人工复核负荷：AI标记的可疑集 + AI漏掉但人判定为NG的（必须捞回来）
    recheck_total = n_recheck + missed
    new_cost = (missed * COST_MISS + fp2 * COST_FP
                + recheck_total * COST_RECHECK) / len(test)

    print(f"\n【AI预筛 + 人工复核可疑集】")
    print(f"  阈值 {thr:.4f}｜AI标记可疑 {n_recheck} 件（{n_recheck/len(test):.1%}）")
    print(f"  可疑集中真NG {ng_in_recheck} 件 → NG密度 {ng_density:.1%}"
          f"（全检基线密度 {base_density:.1%}，提升 {ng_density/base_density:.1f}倍）")
    print(f"  漏检 {missed}（保守计，含AI未标记但真NG）｜召回 {ai_recall:.1%}"
          f"（人工基线 {human_recall:.1%}）")
    print(f"  人工复核负荷 {recheck_total/len(test):.1%}（原 100%）"
          f" → 工作量下降 {(1-recheck_total/len(test))*100:.1f}%")
    print(f"  单位判定成本 {human_full_cost:.4f} → {new_cost:.4f}"
          f"（{'改善' if new_cost < human_full_cost else '恶化'} "
          f"{abs(new_cost-human_full_cost)/human_full_cost*100:.1f}%）")

    # ---------- 验收判定 ----------
    print("\n【验收标准逐条判定】")
    c1 = ai_recall >= human_recall
    c2 = recheck_total / len(test) < 1.0
    c3 = ng_density > base_density * 1.5
    print(f"  ① 漏检不劣于人工：召回 {ai_recall:.1%} vs 人工 {human_recall:.1%} → "
          f"{'✅ 通过' if c1 else '❌ 未通过'}")
    print(f"  ② 人工复核工作量下降：{recheck_total/len(test):.1%} vs 100% → "
          f"{'✅ 通过' if c2 else '❌ 未通过'}")
    print(f"  ③ 可疑集NG密度显著提升：{ng_density:.1%} vs {base_density:.1%} "
          f"（{ng_density/base_density:.1f}倍）→ {'✅ 通过' if c3 else '❌ 未通过'}")

    # ---------- 附加：失效模式分类 ----------
    print("\n【附加】失效模式分类（AI 的第二项能力）")
    ng_df = df[df["true_defect"] == 1].copy()
    modes = sorted(m for m in ng_df["defect_mode"].unique() if m != "N/A")
    if len(ng_df) >= 60 and len(modes) >= 3:
        from sklearn.model_selection import train_test_split
        Xm, ym = build_xy(ng_df)
        ym = ng_df["defect_mode"].values
        Xtr2, Xte2, ytr2, yte2 = train_test_split(
            Xm, ym, test_size=0.3, random_state=42, stratify=ym)
        clf_m = GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                           learning_rate=0.08, random_state=42)
        clf_m.fit(Xtr2, ytr2)
        pred_m = clf_m.predict(Xte2)
        acc = float((pred_m == yte2).mean())
        print(f"  训练 {len(Xtr2)}｜测试 {len(Xte2)}｜模式数 {len(modes)}")
        print(f"  分类准确率 {acc:.1%}")
        print("  各模式召回:")
        for m in modes:
            sel = yte2 == m
            if sel.sum() == 0:
                continue
            r = float((pred_m[sel] == m).mean())
            print(f"    {m:16s} n={int(sel.sum()):3d} 召回 {r:.1%}")
        print(f"  注意：分类准确率受样本量影响小模式拖累 —— "
              f"真实场景应先解决'高价值失效模式的样本不足'，而不是换更深的模型。")
        mode_metrics = dict(准确率=round(acc, 4),
                             模式数=len(modes),
                             各模式召回={m: round(float((pred_m[yte2 == m] == m).mean()), 4)
                                      for m in modes if (yte2 == m).sum() > 0})
    else:
        mode_metrics = {}

    # ---------- 落盘 ----------
    summary = pd.DataFrame([
        dict(方案="现状·人工全检", 漏检=fn, 召回率=round(human_recall, 4),
             误报=human_fp, 复核负荷=1.0, 单位成本=round(human_full_cost, 4),
             可疑集NG密度=None),
        dict(方案="AI预筛+人工复核可疑集", 漏检=missed, 召回率=round(ai_recall, 4),
             误报=fp2, 复核负荷=round(recheck_total/len(test), 4),
             单位成本=round(new_cost, 4), 可疑集NG密度=round(ng_density, 4)),
    ])
    summary.to_csv(os.path.join(OUT, "AI介入点验收.csv"), index=False, encoding="utf-8-sig")
    print(f"\n输出: {OUT}/AI介入点验收.csv")

    out = dict(
        场景="NPI导入 — AI预筛层（减少无效复核，不替代判定）",
        数据="合成脱敏数据 npi_runs.csv（种子20261022）",
        划分="按时间 70/30",
        AI介入点="AI 预筛 → 人工只复核 AI 标记的可疑集",
        阈值=round(float(thr), 4),
        验收=dict(
            硬约束_召回不劣于人工=dict(AI召回=round(ai_recall, 4),
                                        人工召回=round(human_recall, 4),
                                        通过=bool(c1)),
            收益_复核负荷下降=dict(新复核负荷=round(recheck_total/len(test), 4),
                                    原复核负荷=1.0, 通过=bool(c2)),
            价值_可疑集NG密度=dict(可疑集密度=round(ng_density, 4),
                                    全检密度=round(base_density, 4),
                                    提升倍数=round(ng_density/base_density, 2),
                                    通过=bool(c3)),
        ),
        单位成本=dict(人工全检=round(human_full_cost, 4), AI预筛=round(new_cost, 4)),
        失效模式分类=mode_metrics,
        结论=("AI在本场景的正确姿势不是替代判定，而是把人工从全检解放到可疑集；"
              "在'是否失效'上AI弱于人（人有机理先验），在'挑出可疑集'上AI有价值。"),
    )
    with open(os.path.join(OUT, "AI介入点验收.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"输出: {OUT}/AI介入点验收.json")
    return summary


if __name__ == "__main__":
    main()
