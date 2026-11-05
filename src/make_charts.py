# -*- coding: utf-8 -*-
"""
作品集图表生成（面试演示用）

生成 4 张图：
  1. 四方法对比（人工 vs 规则 vs ML vs 大模型）—— 为什么 AI 不能替代判定
  2. 归因排序图（三个层级的因子富集度）—— AI 的第一个介入点是排序
  3. 三方法 AUC 对比（统计富集 / Wilson下界 / 机器学习）—— 统计打赢 ML
  4. 介入点验收看板（预筛层未通过）—— 失败的诚实呈现

数据全部来自 out/ 下的验收产物，不重新计算，保证与文档数字 100% 一致。

用法：
  python3 src/make_charts.py
输出：
  out/figures/*.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# ---------- 中文字体 ----------
_CANDIDATES = ["PingFang SC", "Heiti TC", "STHeiti", "Songti SC",
               "Hiragino Sans GB", "Arial Unicode MS"]
_avail = {f.name for f in font_manager.fontManager.ttflist}
_FONT = next((c for c in _CANDIDATES if c in _avail), None)
if _FONT is None:
    print("⚠️ 未找到中文字体，图中中文可能显示为方块")
    plt.rcParams["font.family"] = "sans-serif"
else:
    plt.rcParams["font.family"] = _FONT
    print(f"✓ 中文字体：{_FONT}")
plt.rcParams["axes.unicode_minus"] = False

# ---------- 配色 ----------
C_HUMAN = "#1F6F4A"    # 人工：绿（唯一胜出）
C_FAIL = "#B23A48"     # 失败：红
C_AI = "#2D5F8B"       # AI：蓝
C_WARN = "#D18B26"     # 警示：橙
C_GREY = "#8A8A8A"
C_GRID = "#E3E3E3"

DPI = 150


def _style(ax, title=None, ylabel=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(colors="#444444", labelsize=9)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color="#1A1A1A", pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#555555")
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {name}")
    return p


def _load(fn):
    with open(os.path.join(OUT, fn), encoding="utf-8") as f:
        return json.load(f)


# ================================================================
# 图1：四方法对比 —— 人工为什么赢
# ================================================================
def chart_method_comparison():
    d = _load("验收指标.json")
    rows = d["指标"]
    methods = [r["方法"] for r in rows]
    short = ["人工判定\n(现有基线)", "规则+统计", "传统ML\n(梯度提升)", "大模型对照"]
    colors = [C_HUMAN, C_FAIL, C_FAIL, C_FAIL]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))

    # (a) 精确率 —— 误报成本
    ax = axes[0]
    vals = [r["精确率"] for r in rows]
    bars = ax.bar(short, vals, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v*100:.1f}%",
                ha="center", fontsize=9.5, fontweight="bold", color="#1A1A1A")
    ax.set_ylim(0, 1.08)
    _style(ax, "(a) 精确率：人工是 AI 的 3 倍", "精确率（越高越好）")

    # (b) 平均单位判定成本
    ax = axes[1]
    vals = [r["平均单位判定成本"] for r in rows]
    bars = ax.bar(short, vals, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=9.5, fontweight="bold", color="#1A1A1A")
    base = vals[0]
    ax.text(0, base + max(vals) * 0.055, "人工基线", ha="center", fontsize=8.8,
            color=C_HUMAN, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.28)
    _style(ax, "(b) 单位判定成本：AI 全部更贵", "平均单位判定成本（越低越好）")

    # (c) 误报率 —— 报警刷屏
    ax = axes[2]
    vals = [r["误报率"] for r in rows]
    bars = ax.bar(short, vals, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.1f}%",
                ha="center", fontsize=9.5, fontweight="bold", color="#1A1A1A")
    ax.set_ylim(0, 1.14)
    _style(ax, "(c) 误报率：AI 会让报警刷屏", "误报率（越低越好）")

    fig.suptitle("实验一：NG初筛 —— 规则 / ML / 大模型 全部弱于人工判定",
                 fontsize=14, fontweight="bold", color="#1A1A1A", y=1.045)
    fig.text(0.5, -0.035,
             "统一操作点：召回率 ≥ 90%　|　合成脱敏数据（种子 20261022），指标不代表真实产线表现",
             ha="center", fontsize=8.8, color="#666666")
    fig.tight_layout()
    return _save(fig, "fig1_四方法对比.png")


# ================================================================
# 图2：归因排序图 —— AI 的第一个介入点是排序
# ================================================================
def chart_attribution_ranking():
    d = _load("归因验收.json")
    rows = d["发生源排序"]
    rows = sorted(rows, key=lambda r: -r["Top1富集度下界"])

    fig, ax = plt.subplots(figsize=(11.5, 6.2))

    for i, r in enumerate(rows):
        lvl = r["因子层级"]
        top1, top2 = r["Top1因子"], r.get("Top2因子")
        e1, elo = r["Top1富集度"], r["Top1富集度下界"]
        e2 = r.get("Top2富集度", 0)
        truth = r["Top1是真凶"]
        c1 = C_HUMAN if truth else C_WARN

        # Top1 条
        ax.barh(i, elo, height=0.42, color=c1, edgecolor="white", linewidth=1.2,
                label="Wilson 置信下界" if i == 0 else None, zorder=3)
        # Top1 原始富集度（浅色延伸）
        ax.barh(i, e1 - elo, left=elo, height=0.42, color=c1, alpha=0.32,
                edgecolor="white", linewidth=1.2, zorder=3)
        # Top2 条
        ax.barh(i + 0.46, e2, height=0.26, color=C_GREY, alpha=0.55,
                edgecolor="white", linewidth=1.0, zorder=3)

        tag = "● Top1 命中真凶" if truth else "○ Top1 非真凶"
        ax.text(e1 + 0.09, i, f"{top1}  富集 {e1:.2f}×  (下界 {elo:.2f}×)   {tag}",
                va="center", fontsize=9.5, fontweight="bold",
                color=C_HUMAN if truth else C_WARN)
        ax.text(e2 + 0.09, i + 0.46, f"{top2}  富集 {e2:.2f}×",
                va="center", fontsize=8.6, color="#666666")

        ax.text(-0.12, i + 0.22, lvl, ha="right", va="center",
                fontsize=11, fontweight="bold", color="#1A1A1A")
        ax.text(-0.12, i + 0.50, f"{r['候选因子数']} 个候选 · Top3覆盖 {r['Top3覆盖率']*100:.0f}%",
                ha="right", va="center", fontsize=8.2, color="#777777")

    ax.set_xlim(0, 6.0)
    ax.set_ylim(-0.7, len(rows) - 0.05)
    ax.invert_yaxis()
    ax.set_xlabel("异常批富集度（该源下异常批占比 ÷ 全局异常批占比）　越大越可能是真凶",
                  fontsize=9.5, color="#555555")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(colors="#444444", labelsize=9)
    ax.xaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_yticks([])

    ax.legend(loc="lower right", frameon=False, fontsize=9)

    fig.suptitle("实验三：发生源排序 —— AI 的第一个介入点不是替代判定，是帮人排序",
                 fontsize=14, fontweight="bold", color="#1A1A1A", y=0.985)
    fig.text(0.5, -0.02,
             "深色=Wilson 95%置信下界（排序键，防小样本假阳性）　浅色=原始富集度　灰=Top2因子　"
             "班次层级仅 3 个候选、差异不显著 —— 诚实的边界",
             ha="center", fontsize=8.6, color="#666666")
    fig.tight_layout()
    return _save(fig, "fig2_归因排序.png")


# ================================================================
# 图3：三方法 AUC 对比 —— 最朴素的统计打赢了机器学习
# ================================================================
def chart_method_auc():
    d = _load("归因验收.json")
    rows = d["批级异常检测"]

    labels, m1, m2, m3, det = [], [], [], [], []
    for r in rows:
        labels.append(f"{r['源类型']}\n({r['源总数']} 个源，{r['真凶源数']} 个真凶)")
        m1.append(r["M1统计富集_AUC"])
        m2.append(r["M2显著性下界_AUC"])
        m3.append(r["M3机器学习_AUC"])
        det.append(r["M1统计富集_检出率"])

    x = np.arange(len(labels))
    w = 0.26

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4),
                                   gridspec_kw={"width_ratios": [1.45, 1]})

    # (a) 三方法 AUC
    b1 = ax.bar(x - w, m1, w, label="M1 统计富集", color=C_HUMAN, edgecolor="white", linewidth=1.2)
    b2 = ax.bar(x, m2, w, label="M2 Wilson下界", color=C_AI, edgecolor="white", linewidth=1.2)
    b3 = ax.bar(x + w, m3, w, label="M3 机器学习", color=C_FAIL, edgecolor="white", linewidth=1.2)
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.028,
                    f"{b.get_height():.2f}", ha="center", fontsize=9,
                    fontweight="bold", color="#1A1A1A")
    ax.axhline(0.5, color="#999999", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(len(labels) - 0.42, 0.52, "随机基线 0.50", fontsize=8.6, color="#888888", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 1.16)
    ax.legend(frameon=False, fontsize=9.2, loc="upper right")
    _style(ax, "(a) AUC：材料批层级 ML 输给最朴素的统计富集", "AUC")

    # (b) 检出率
    bars = ax2.bar(x, [d_ * 100 for d_ in det], 0.44,
                   color=[C_HUMAN, C_WARN], edgecolor="white", linewidth=1.2)
    for b, d_ in zip(bars, det):
        ax2.text(b.get_x() + b.get_width() / 2, d_ * 100 + 2.4, f"{d_*100:.0f}%",
                 ha="center", fontsize=10, fontweight="bold", color="#1A1A1A")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l.replace("\n", "\n") for l in labels], fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("真凶检出率（%）", fontsize=9.5, color="#555555")
    ax2.set_title("(b) 统计富集度的真凶检出率", fontsize=12, fontweight="bold",
                  color="#1A1A1A", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(colors="#444444", labelsize=9)
    ax2.yaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle("实验三：为什么最朴素的统计富集度打赢了随机森林",
                 fontsize=14, fontweight="bold", color="#1A1A1A", y=1.02)
    fig.text(0.5, -0.04,
             "材料批层级仅 10 个候选源 —— 样本量太小，ML 学不动；统计富集只需两个计数，样本效率高得多",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout()
    return _save(fig, "fig3_统计赢过机器学习.png")


# ================================================================
# 图4：介入点验收看板 —— 失败的诚实呈现
# ================================================================
def chart_entrypoint_scorecard():
    d = _load("AI介入点验收.json")
    ac = d["验收"]

    items = [
        ("硬约束：召回不劣于人工",
         f"AI {ac['硬约束_召回不劣于人工']['AI召回']*100:.1f}%  vs  人工 {ac['硬约束_召回不劣于人工']['人工召回']*100:.1f}%",
         ac["硬约束_召回不劣于人工"]["通过"]),
        ("收益：复核负荷下降",
         f"{ac['收益_复核负荷下降']['新复核负荷']*100:.1f}%  vs  原 {ac['收益_复核负荷下降']['原复核负荷']*100:.1f}%" + "   (通过)",
         ac["收益_复核负荷下降"]["通过"]),
        ("价值：可疑集 NG 密度",
         f"提升 {ac['价值_可疑集NG密度']['提升倍数']:.2f}×（几乎无提升）",
         ac["价值_可疑集NG密度"]["通过"]),
    ]

    fig = plt.figure(figsize=(13.2, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.52, wspace=0.30)

    # (a) 三条验收
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (name, detail, passed) in enumerate(items):
        c = C_HUMAN if passed else C_FAIL
        badge = "通过" if passed else "未通过"
        ax.add_patch(plt.Rectangle((i + 0.03, 0.12), 0.94, 0.74,
                                   facecolor=c, alpha=0.10, edgecolor=c,
                                   linewidth=1.8, zorder=1))
        ax.text(i + 0.09, 0.70, f"{i+1}. {name}", fontsize=11, fontweight="bold",
                color="#1A1A1A", zorder=3)
        ax.text(i + 0.09, 0.50, detail, fontsize=9.8, color="#555555", zorder=3)
        ax.text(i + 0.09, 0.26, badge, fontsize=13, fontweight="bold", color=c, zorder=3)
    ax.set_title("(a) 实验二验收：三条不通过两条 —— 这个介入点被否决",
                 fontsize=12.5, fontweight="bold", color="#1A1A1A", pad=8, loc="left")

    # (b) 单位成本恶化
    ax2 = fig.add_subplot(gs[1, 0])
    uc = d["单位成本"]
    vals = [uc["人工全检"], uc["AI预筛"]]
    bars = ax2.bar(["人工全检", "AI预筛"], vals, 0.5,
                   color=[C_HUMAN, C_FAIL], edgecolor="white", linewidth=1.2)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}",
                 ha="center", fontsize=9.5, fontweight="bold", color="#1A1A1A")
    ax2.text(1, vals[1] * 0.5, "恶化\n137%", ha="center", fontsize=11,
             fontweight="bold", color="white", zorder=5)
    ax2.set_ylim(0, max(vals) * 1.25)
    _style(ax2, "(b) 单位成本", "单位成本（越低越好）")

    # (c) 失效模式分类准确率
    ax3 = fig.add_subplot(gs[1, 1:])
    modes = d["失效模式分类"]["各模式召回"]
    names = list(modes.keys())
    vals = [modes[k] * 100 for k in names]
    colors = [C_FAIL if v < 50 else C_WARN for v in vals]
    bars = ax3.bar(names, vals, 0.6, color=colors, edgecolor="white", linewidth=1.2)
    for b, v, k in zip(bars, vals, names):
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%",
                 ha="center", fontsize=8.8, fontweight="bold", color="#1A1A1A")
    ax3.axhline(d["失效模式分类"]["准确率"] * 100, color="#555555",
                linestyle="--", linewidth=1.2, zorder=1)
    ax3.text(len(names) - 0.35, d["失效模式分类"]["准确率"] * 100 + 2.2,
             f"整体准确率 {d['失效模式分类']['准确率']*100:.1f}%",
             fontsize=8.8, color="#555555", ha="right")
    ax3.set_ylim(0, 78)
    _style(ax3, "(c) 失效模式分类召回率（仅辅助排序，不可自动判定）", "召回率 %")

    fig.suptitle("实验二：AI 预筛层 —— 验收未通过，如实保留",
                 fontsize=14, fontweight="bold", color="#1A1A1A", y=0.985)
    fig.text(0.5, -0.02,
             "结论：在这个信号强度下（单片 AUC 0.69），AI 预筛不划算 —— 留作反面证据，不是亮点",
             ha="center", fontsize=9, color="#666666")
    return _save(fig, "fig4_介入点验收看板.png")


def main():
    print(f"图表输出目录：{FIG}")
    chart_method_comparison()
    chart_attribution_ranking()
    chart_method_auc()
    chart_entrypoint_scorecard()
    print("完成。")


if __name__ == "__main__":
    main()
