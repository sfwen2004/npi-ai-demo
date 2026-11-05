#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NPI导入阶段 — 脱敏/合成数据集生成器
=====================================
场景：半导体设备/封测产线在 NPI（EVT→DVT→PVT→量产导入）阶段的良率爬坡。

数据性质声明（重要，面试时需能讲清）：
- 本数据集为 **合成数据（synthetic）**，由公开的工艺常识 + 结构化规则生成，
  **不含任何企业的真实生产数据、客户数据或保密信息**。
- 生成逻辑刻意复现了 NPI 阶段真实存在的四类"数据陷阱"：
  T1 批次效应（不同 lot / 机台 / 材料批 的系统性偏移）
  T2 阶段漂移（爬坡期工艺参数随调整而漂移 → 分布漂移）
  T3 标注不一致（人工判定"OK/NG"存在约 4% 不一致，且集中在边界样本）
  T4 稀疏失败（真正的高价值失效模式样本极少，正类极度不平衡）
- 所有量级为示意，不对应任何真实产线的产能或良率水平。

数据字典：
  run_id          批次内单片编号
  lot             批次号（同一 lot 的片子共享材料批与机台配置）
  stage           NPI 阶段: EVT / DVT / PVT / MP
  date            生产日期（构造）
  tool_id         机台编号（T1 批次效应来源）
  material_lot    材料批号（T1 批次效应来源）
  param_temp      工艺温度设定值
  param_press     工艺压力设定值
  param_time      工艺时间设定值
  tool_age_days   机台服役天数（设备老化 → 异常率上升）
  shift           班次: A/B/C
  defect_flag     人工判定结果: 1=NG, 0=OK（**含标注不一致，见 T3**）
  defect_mode     失效模式标签（OK 时为 N/A）
  true_defect     无噪声"真值"标签（仅用于评估模型，不给产线看）
  judge_conf      标注员判定置信度（低置信度样本即争议样本）

输出：data/npi_runs.csv, data/defect_modes.csv
"""
import numpy as np
import pandas as pd
import os

RNG_SEED = 20261022          # 固定种子 → 结果可复现
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# ---------------------------------------------------------------- 基础参数
STAGE_PLAN = {                # 每个阶段的片数、基准良率、参数波动幅度
    "EVT": dict(n=520, base_yield=0.62, p_noise=0.030),
    "DVT": dict(n=780, base_yield=0.78, p_noise=0.020),
    "PVT": dict(n=1040, base_yield=0.91, p_noise=0.012),
    "MP":  dict(n=1560, base_yield=0.96, p_noise=0.008),
}

# 失效模式定义：w=在各阶段的有效权重, mu/sd=参数敏感方向(以温度为例)
DEFECT_MODES = {
    "M1_气泡":      dict(w=0.26, temp=+2.2, press=-1.1, time=+0.8, desc="塑封体内部气泡，与升压速率/排气相关"),
    "M2_内引脚近接": dict(w=0.20, temp=+1.4, press=+1.9, time=+1.2, desc="内部引脚间距不足，塑封收缩与引脚框架应力相关"),
    "M3_分层":      dict(w=0.17, temp=-1.6, press=+0.6, time=+1.5, desc="界面分层，与材料界面结合力及降温曲线相关"),
    "M4_溢料":      dict(w=0.15, temp=+0.9, press=-1.7, time=-0.7, desc="溢料/飞边，与压力及模具配合相关"),
    "M5_位移":      dict(w=0.12, temp=-0.7, press=+0.5, time=-2.1, desc="芯片偏移/位置精度不良，与固化时间相关"),
    "M6_其他":      dict(w=0.10, temp=+0.4, press=+0.3, time=+0.4, desc="其他未分类模式"),
}
# 真实失效模式的相对权重会随阶段漂移：爬坡早期气泡/近接多，后期收敛
MODE_STAGE_TILT = {
    "EVT": {"M2_内引脚近接": 1.8, "M5_位移": 1.5, "M3_分层": 1.2},
    "DVT": {"M2_内引脚近接": 1.3, "MM": 1.0},
    "PVT": {"M1_气泡": 0.7, "M4_溢料": 0.8},
    "MP":  {"M3_分层": 1.4, "M6_其他": 1.3},
}


def _stage_weights(stage):
    """按阶段倾斜调整失效模式权重"""
    w = {k: v["w"] for k, v in DEFECT_MODES.items()}
    for k, mul in MODE_STAGE_TILT.get(stage, {}).items():
        if k in w:
            w[k] *= mul
    tot = sum(w.values())
    return np.array([w[k] / tot for k in DEFECT_MODES]), list(DEFECT_MODES.keys())


def generate():
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    lot_seq = 0
    # 全局"真凶"集合：材料批 / 机台 / 班次（跨批持续的真实发生源）
    BAD_MATERIALS, BAD_TOOLS, BAD_SHIFTS = set(), set(), set()
    ALL_LOTS = []          # (stage, cfg, lot) 三元组，两阶段生成用

    for stage, cfg in STAGE_PLAN.items():
        n = cfg["n"]
        n_lots = max(20, n // 22)

        # --- T1 批次效应：每 lot 一个系统性偏移向量（温度/压力/时间/良率）
        # 关键：**一个材料批会覆盖多个生产批**（真实场景如此），
        #   否则"材料批"这个发生源只有1-2个样本，根本无法做聚合归因。
        #   这里让材料批以"覆盖3-5个生产批"的方式重复使用。
        # 材料批池更小 → 每个材料批覆盖更多生产批（真实产线：一个料批跑很多批）
        # 这既让"材料批"这个发生源有足够样本可聚合，也让坏料的影响可被观测到。
        mat_pool_size = max(6, n_lots // 7)
        mat_pool = [f"M{i:04d}" for i in range(1, mat_pool_size + 1)]
        mat_seq = []
        while len(mat_seq) < n_lots:
            blk = list(mat_pool)
            rng.shuffle(blk)
            mat_seq.extend(blk)
        mat_seq = mat_seq[:n_lots]
        lots = []
        for i_lot in range(n_lots):
            lot_seq += 1
            lots.append(dict(
                lot=f"L{lot_seq:04d}",
                tool_id=f"T{rng.integers(1, 13):02d}",          # 12台机台
                material_lot=mat_seq[i_lot],                     # 材料批（跨批复用）
                lot_temp_off=rng.normal(0, 0.9),                 # 批次温度偏移
                lot_press_off=rng.normal(0, 0.8),
                lot_time_off=rng.normal(0, 0.7),
                lot_yield_off=rng.normal(0, 0.014),              # 批次良率偏移
                lot_maintenance=rng.random() < 0.12,            # 12%批次处于维护后初期
                # --- 刻意注入"发生源"：让部分批/材料批/机台/班次成为真凶，
                #     否则归因任务无从验证（AI总得有个要找的东西）。
                bad_lot=False,
            ))
            lot = lots[-1]
            # 注入1: 少量批次自身异常（来料/操作）
            if rng.random() < 0.10:
                lot["bad_lot"] = True
                lot["lot_yield_off"] -= rng.uniform(0.06, 0.14)
            # 注入2/3/4: 真凶是**材料批/机台/班次**的属性（跨批持续），
            #   所以必须挂在实体上，而不是挂在某个 lot 上。
            #   注意：材料批/机台会跨批复用，随机注入会导致"坏源数量"随机波动，
            #   归因评估就没法稳定对比。改为**确定性地挑选固定数量的坏源**：
            #   这既保证评估有足够的真值样本，也符合真实场景
            #   （产线上就是"某几批料/某几台机"确定性地有问题，不是随机发生）。
            #   （实体清单在下方 stage 循环结束后统一生成）

        # --- 机台老化：机台服役天数
        # 关键：**必须排序后再遍历**。
        #   若直接遍历 set，迭代顺序随 PYTHONHASHSEED 变化 → 随机数流的
        #   消耗顺序不同 → 整个数据集每次运行都不一样 → 作品集不可复现。
        #   （这是实测踩到的真 bug：同一脚本两次运行产出不同数据。）
        tool_age = {t: int(rng.integers(30, 1500)) for t in
                    sorted({l["tool_id"] for l in lots})}
        # 把第二阶段需要的量固化到 lot 上（第二阶段不再有 n / n_lots / tool_age 作用域）
        for lot in lots:
            lot["_age_base"] = tool_age[lot["tool_id"]]
            lot["_k"] = max(6, n // n_lots)

        # 第一阶段只建批（不生成 run），因为"坏源"要在看到全部实体后才能确定性地挑选
        ALL_LOTS.extend((stage, cfg, lot) for lot in lots)

    # ------------------------------------------------------------------
    # 确定性地挑选坏源（发生源）
    # ------------------------------------------------------------------
    # 为什么要确定性挑选而不是随机注入：
    #   随机注入时坏源数量随随机数波动，归因评估的"真值样本数"忽多忽少，
    #   一次跑出 AUC 0.85、下一次 0.46，无法判断是方法有效还是抽样运气。
    #   确定性地挑固定数量 → 评估可复现、可对比。
    all_tools = sorted({lot["tool_id"] for _, _, lot in ALL_LOTS})
    all_mats = sorted({lot["material_lot"] for _, _, lot in ALL_LOTS})
    # 坏源数量要够"统计上可评估"：太少（1-2个）时 AUC 会退化成 1.0 之类的假象，
    # 太多则真凶之间互相混淆。12台机台取3台、约25个材料批取5个，是可评估的量级。
    n_bad_tool = max(3, len(all_tools) // 4)      # 12台机台 → 3台坏
    n_bad_mat = max(4, len(all_mats) // 5)       # 约25个材料批 → 5个坏
    BAD_TOOLS = set(rng.choice(all_tools, size=min(n_bad_tool, len(all_tools)),
                               replace=False).tolist())
    BAD_MATERIALS = set(rng.choice(all_mats, size=min(n_bad_mat, len(all_mats)),
                                   replace=False).tolist())
    # 班次：C班（夜班）最容易出问题，只定 1 个
    BAD_SHIFTS = {"C"}

    # ------------------------------------------------------------------
    # 第二阶段：生成 run 级数据
    # ------------------------------------------------------------------
    for stage, cfg, lot in ALL_LOTS:
        w_modes, mode_names = _stage_weights(stage)
        if True:
            k = lot["_k"]
            for i in range(k):
                # --- 工艺参数：以设定值为中心，受批次偏移 + 批内波动
                # 机台劣化 → 控制精度下降 → 批内参数离散度放大（真凶的物理痕迹）
                _drift = 2.6 if lot["tool_id"] in BAD_TOOLS else 1.0
                temp = 175 + lot["lot_temp_off"] + rng.normal(0, cfg["p_noise"] * 100 * _drift)
                press = 8.0 + lot["lot_press_off"] + rng.normal(0, cfg["p_noise"] * 40 * _drift)
                time_ = 95 + lot["lot_time_off"] + rng.normal(0, cfg["p_noise"] * 300)
                age = lot["_age_base"] + int(rng.integers(0, 60))
                shift = rng.choice(["A", "B", "C"], p=[0.4, 0.35, 0.25])

                # --- 真值失效概率：基准良率 × 批次偏移 × 阶段噪声
                p_fail = 1 - cfg["base_yield"]
                p_fail += lot["lot_yield_off"]
                p_fail += 0.30 * cfg["p_noise"] * rng.normal(0, 1)   # 批内随机（弱于参数效应）
                # --- T2 阶段漂移：机台老化让异常率上升
                p_fail += max(0.0, (age - 900)) / 1000 * 0.035
                # --- 维护后初期缺陷率偏高
                if lot["lot_maintenance"]:
                    p_fail += 0.008
                # --- C班（夜班）人员/状态差异 → 轻微升高
                if shift == "C":
                    p_fail += 0.006
                # --- 注入的"发生源"效应（真凶必须真的造成损失，否则归因无从验证）
                #     真实发生源不只是"多坏了"，还会"让过程漂移/变散"——
                #     坏料导致参数窗口需要重新适应，机台劣化导致控制精度下降。
                #     这两项让发生源在批级参数上留下可检测的痕迹。
                if lot["material_lot"] in BAD_MATERIALS:
                    p_fail += 0.055          # 坏料：影响该材料批的所有批次
                if lot["tool_id"] in BAD_TOOLS:
                    p_fail += 0.040          # 机台劣化：影响该机台的所有批次
                if shift in BAD_SHIFTS:
                    p_fail += 0.030          # 班次状态异常
                # --- 核心机理第一步：参数偏离本身抬高失效概率
                #     （物理事实：偏离工艺窗口越远，越可能出缺陷）
                #     这一步必须在算 p_fail 之前，因为"是否失效"也要由参数驱动，
                #     否则参数只决定"哪种失效"，不出"是否失效"，信号就弱到无法建模。
                z_t0 = (temp - 175.0) / 2.0
                z_p0 = (press - 8.0) / 1.0
                z_m0 = (time_ - 95.0) / 8.0
                dev_norm = (abs(z_t0) + abs(z_p0) + abs(z_m0))
                p_fail += 0.030 * dev_norm ** 1.05     # 机理非线性：偏离越大，代价越高

                p_fail = min(max(p_fail, 0.002), 0.85)

                # --- 核心机理：工艺参数相对设定值的偏离 → 各失效模式的风险权重
                #     这是本数据集的灵魂：参数不是"记录用"，而是"因果用"。
                #     偏离量以设定值为中心做标准化：z_temp 等
                z_temp = (temp - 175.0) / 2.0
                z_press = (press - 8.0) / 1.0
                z_time = (time_ - 95.0) / 8.0
                mode_risk = {}
                for m in mode_names:
                    d = DEFECT_MODES[m]
                    # 该模式在三个参数方向上的"不利偏离"投影
                    exposure = (d["temp"] * z_temp + d["press"] * z_press
                                + d["time"] * z_time)
                    # exposure 越大 → 该模式越易发生（指数化，机理非线性）
                    mode_risk[m] = w_modes[mode_names.index(m)] * np.exp(0.55 * exposure)
                # 归一化为条件失效概率：给定参数偏离，各模式的相对可能性
                mr_total = sum(mode_risk.values())
                cond_p = {m: v / mr_total for m, v in mode_risk.items()}

                true_defect = int(rng.random() < p_fail)

                if true_defect:
                    # 失效模式按"给定工艺参数下的条件概率"抽取
                    probs = np.array([cond_p[m] for m in mode_names])
                    probs = probs / probs.sum()
                    mode = mode_names[int(rng.choice(len(mode_names), p=probs))]
                else:
                    mode = "N/A"

                # --- T3 标注不一致：真实OK可能被误判NG；真实NG可能被误判OK
                #     不一致主要发生在"接近判定边界"的样本（参数处于中间区间的比例更高）
                boundaryish = (
                    (abs(temp - 175) < 1.6) + (abs(press - 8.0) < 1.3)
                    + (abs(time_ - 95) < 2.2) + (shift == "C")
                ) > 1
                # 真实场景中不对称：漏标（NG判为OK，真实缺陷流出）代价高，
                # 判定员倾向保守 → 漏标率 > 误标率
                if true_defect == 1:
                    mislabel_p = 0.085 if boundaryish else 0.022   # 漏标
                else:
                    mislabel_p = 0.045 if boundaryish else 0.010   # 误标
                if rng.random() < mislabel_p:
                    defect_flag = 1 - true_defect
                else:
                    defect_flag = true_defect

                # 标注员置信度：争议样本低
                conf = float(np.clip(rng.beta(3.0, 1.2) - (0.55 if boundaryish else 0.0), 0.05, 0.99))

                # --- 记录"这个批的异常由谁造成"（真值，仅评估用，产线上不存在） ---
                # 优先级：批次自身 > 材料批 > 机台 > 班次（贴近现场排查优先级）
                if lot["bad_lot"]:
                    cause_type, cause_id = "批次自身", lot["lot"]
                elif lot["material_lot"] in BAD_MATERIALS:
                    cause_type, cause_id = "材料批", lot["material_lot"]
                elif lot["tool_id"] in BAD_TOOLS:
                    cause_type, cause_id = "机台", lot["tool_id"]
                elif shift in BAD_SHIFTS:
                    cause_type, cause_id = "班次", shift
                else:
                    cause_type, cause_id = "", ""

                rows.append(dict(
                    run_id=f"{stage}_{lot['lot']}_{i:03d}",
                    lot=lot["lot"], stage=stage,
                    date=pd.Timestamp("2026-01-06") + pd.Timedelta(days=int(rng.integers(0, 210))),
                    tool_id=lot["tool_id"], material_lot=lot["material_lot"],
                    cause_type=cause_type, cause_id=cause_id,
                    param_temp=round(float(temp), 3),
                    param_press=round(float(press), 4),
                    param_time=round(float(time_), 2),
                    tool_age_days=age, shift=shift,
                    defect_flag=defect_flag, defect_mode=mode,
                    true_defect=true_defect, judge_conf=round(conf, 3),
                ))

    df = pd.DataFrame(rows).sort_values(["date", "run_id"]).reset_index(drop=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "npi_runs.csv"), index=False)

    # 保存"真凶清单"（真值，仅用于评估归因是否找对；产线上不存在此文件）
    truth = pd.DataFrame(
        [dict(因子类型="材料批", 因子=v) for v in sorted(BAD_MATERIALS)] +
        [dict(因子类型="机台", 因子=v) for v in sorted(BAD_TOOLS)] +
        [dict(因子类型="班次", 因子=v) for v in sorted(BAD_SHIFTS)])
    truth.to_csv(os.path.join(OUT_DIR, "ground_truth_causes.csv"), index=False, encoding="utf-8-sig")

    # 失效模式字典
    md = pd.DataFrame([
        dict(mode=k, weight_base=v["w"], d_temp=v["temp"], d_press=v["press"],
             d_time=v["time"], desc=v["desc"])
        for k, v in DEFECT_MODES.items()
    ])
    md.to_csv(os.path.join(OUT_DIR, "defect_modes.csv"), index=False)

    # ---- 自检输出
    print("=" * 66)
    print("合成数据集生成完成")
    print("=" * 66)
    print(f"总样本 {len(df)}｜随机种子 {RNG_SEED}")
    print("\n各阶段样本数与良率（真值 vs 人工判定）:")
    g = df.groupby("stage").agg(
        n=("run_id", "count"),
        true_yield=("true_defect", lambda s: 1 - s.mean()),
        label_yield=("defect_flag", lambda s: 1 - s.mean()),
        n_true_ng=("true_defect", "sum"),
    )
    g["标注偏差_百分点"] = (g["label_yield"] - g["true_yield"]) * 100
    print(g.round(4).to_string())

    print("\n四类数据陷阱的量化:")
    # T1
    lot_y = df.groupby("lot").apply(lambda d: 1 - d["true_defect"].mean(), include_groups=False)
    print(f"  T1 批次效应: 批间良率标准差 {lot_y.std():.4f}（极差 {lot_y.max()-lot_y.min():.4f}）")
    # T2
    drift = df.groupby("stage").apply(lambda d: 1 - d["true_defect"].mean(), include_groups=False)
    print(f"  T2 阶段漂移: 阶段间良率 {drift.round(3).to_dict()}")
    # T3
    inv = ((df["true_defect"] == 1) & (df["defect_flag"] == 0)).sum()
    fp = ((df["true_defect"] == 0) & (df["defect_flag"] == 1)).sum()
    print(f"  T3 标注不一致: 漏标 {inv} / 误标 {fp}，不一致率 {(inv+fp)/len(df)*100:.2f}%")
    # T4
    print(f"  T4 类别不平衡: 正类占比 {df['true_defect'].mean()*100:.2f}%，"
          f"最少模式样本 {df['defect_mode'].value_counts().drop('N/A').min()} 件")

    # ---- 因果性自检：参数偏离是否真的驱动了失效模式？
    # 若此检验不通过，则"AI找参数-缺陷关系"的前提不成立，整个方案失去基础。
    print("\n[因果自检] 参数偏离 → 失效模式的条件关联（期望：符号与机理一致）:")
    ng = df[df["true_defect"] == 1].copy()
    for m in ["M1_气泡", "M2_内引脚近接", "M3_分层", "M5_位移"]:
        d = DEFECT_MODES[m]
        sub = ng[ng["defect_mode"] == m]
        if len(sub) < 12:
            continue
        # 该模式下，参数偏离的均值应与该模式的敏感方向同号
        zt = ((sub["param_temp"] - 175.0) / 2.0).mean()
        zp = ((sub["param_press"] - 8.0) / 1.0).mean()
        ztm = ((ng["param_temp"] - 175.0) / 2.0).mean()
        zpm = ((ng["param_press"] - 8.0) / 1.0).mean()
        ok_t = np.sign(zt - ztm) == np.sign(d["temp"]) or abs(zt - ztm) < 0.05
        ok_p = np.sign(zp - zpm) == np.sign(d["press"]) or abs(zp - zpm) < 0.05
        print(f"  {m:16s} n={len(sub):3d}｜Δz_temp={zt-ztm:+.3f}(期望{d['temp']:+.1f})"
              f" {'✓' if ok_t else '✗'}｜Δz_press={zp-zpm:+.3f}(期望{d['press']:+.1f})"
              f" {'✓' if ok_p else '✗'}")
    # 参数对总体缺陷率的影响（应为正：偏离越大越易坏）
    df["_dev"] = (np.abs(df["param_temp"]-175)/2 + np.abs(df["param_press"]-8)/1
                  + np.abs(df["param_time"]-95)/8)
    corr = df["_dev"].corr(df["true_defect"])
    print(f"  参数偏离度与缺陷的相关系数 r = {corr:+.4f}（期望显著为正）")
    assert corr > 0.05, "因果自检失败：参数未驱动缺陷"
    print(f"\n输出: {OUT_DIR}")
    return df


if __name__ == "__main__":
    generate()
