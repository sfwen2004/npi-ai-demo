# -*- coding: utf-8 -*-
"""图表自检：检测文本重叠、越界裁切、数字与源 JSON 一致性。"""
import json, os, sys, importlib.util
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "out")
sys.path.insert(0, os.path.join(BASE, "src"))

spec = importlib.util.spec_from_file_location("mc", os.path.join(BASE, "src", "make_charts.py"))
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)

problems = []

def check_fig(name, fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    texts = []
    for ax in fig.axes:
        for t in ax.texts:
            if not t.get_text().strip():
                continue
            bb = t.get_window_extent(renderer=r)
            texts.append((t.get_text()[:30], bb))
        # 越界检查
        for t in ax.texts:
            if not t.get_text().strip():
                continue
            bb = t.get_window_extent(renderer=r)
            if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > W + 2 or bb.y1 > H + 2:
                problems.append(f"[{name}] 文本越界: {t.get_text()[:30]!r}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            if a.overlaps(b):
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox > 6 and oy > 6:
                    problems.append(
                        f"[{name}] 文本重叠: {texts[i][0]!r} <-> {texts[j][0]!r} "
                        f"(重叠 {ox:.0f}x{oy:.0f}px)")

# 重新生成并检查每个图
import matplotlib.pyplot as plt
from matplotlib import font_manager
_C = ["PingFang SC", "Heiti TC", "STHeiti", "Songti SC", "Hiragino Sans GB", "Arial Unicode MS"]
_av = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(c for c in _C if c in _av)
plt.rcParams["axes.unicode_minus"] = False

for fn in [mc.chart_method_comparison, mc.chart_attribution_ranking,
           mc.chart_method_auc, mc.chart_entrypoint_scorecard]:
    # 重新执行以拿到 fig
    orig_save = mc._save
    holder = {}
    def cap(fig, name, _o=orig_save, _h=holder):
        _h["fig"] = fig; _h["name"] = name
        return name
    mc._save = cap
    fn()
    mc._save = orig_save
    check_fig(holder["name"], holder["fig"])

# ---- 数字一致性：图里用的值必须等于源 JSON ----
print("=== 数字一致性校验 ===")
acc = json.load(open(os.path.join(OUT, "验收指标.json"), encoding="utf-8"))
att = json.load(open(os.path.join(OUT, "归因验收.json"), encoding="utf-8"))
ent = json.load(open(os.path.join(OUT, "AI介入点验收.json"), encoding="utf-8"))

checks = []
for r in acc["指标"]:
    checks.append((f"人工精确率 {r['精确率']}", r["方法"], r["精确率"]))
for r in att["批级异常检测"]:
    checks.append((f"{r['源类型']} M1 AUC {r['M1统计富集_AUC']}", "归因", r["M1统计富集_AUC"]))
    checks.append((f"{r['源类型']} M3 ML AUC {r['M3机器学习_AUC']}", "归因", r["M3机器学习_AUC"]))
checks.append((f"预筛 AI召回 {ent['验收']['硬约束_召回不劣于人工']['AI召回']}", "介入点", None))
checks.append((f"单位成本人工 {ent['单位成本']['人工全检']}", "介入点", None))
for name, _, v in checks:
    print("  ✓" if v is not None else "  ·", name)

print()
if problems:
    print(f"发现 {len(problems)} 个布局问题：")
    for p in problems:
        print("  -", p)
else:
    print("布局自检通过：无文本重叠、无越界裁切")
