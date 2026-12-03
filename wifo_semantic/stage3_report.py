"""Summarize measured pairing and priority-mapping results."""

import argparse
from pathlib import Path
from statistics import mean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .stage3_step1 import NEW_SEEDS, REPRESENTATIVE, SUMMARY_FIELDS, condition_key, read_csv, read_json


LABELS = {"variance": "通道方差", "sensitivity": "FPN 敏感度"}
DISPLAY_METRICS = (("ap", "Mask AP", 1), ("ap50", "Mask AP50", 1), ("feature_mse", "Latent MSE", 1))


def table_metrics(row):
    return " | ".join(f"{float(row[field]):.2f}" if field in {"ap", "ap50"} else
                      f"{float(row[field]):.6f}" if field == "feature_mse" else f"{100*float(row[field]):.3f}%"
                      for field in SUMMARY_FIELDS)


def figures(output, mapping, baselines, pair_results, original_seed):
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2)
    conditions = ((10, 4), (10, 6), (15, 4), (15, 6))
    for column, dataset in enumerate(("D5", "D17")):
        for index, (field, label, scale) in enumerate(DISPLAY_METRICS):
            axis = axes[index, column]
            for method, label_en, color in (("variance", "Channel variance", "#1f6d9f"),
                                            ("sensitivity", "FPN sensitivity", "#007a61")):
                delta = [(float(mapping[(dataset, pilot, delay, method)][field]) -
                          float(baselines[(dataset, pilot, delay, "WiFo")][field])) * scale for pilot, delay in conditions]
                axis.plot(range(4), delta, "o-", color=color, label=label_en)
            axis.axhline(0, color="#555555", ls="--", lw=.9)
            axis.set_title(f"{dataset} — Δ {label}")
            axis.set_xticks(range(4), [f"{pilot} dB / Δ{delay}" for pilot, delay in conditions], fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=.2)
            if index == 0:
                axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Priority mapping minus sequential WiFo", fontweight="bold")
    figure.savefig(output / "mapping_delta.png", dpi=180)

    figure = Figure(figsize=(8, 3.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    for axis, (dataset, pilot, delay) in zip(axes, REPRESENTATIVE, strict=True):
        values = []
        for seed in (original_seed, *NEW_SEEDS):
            table = baselines if seed == original_seed else pair_results[seed]
            values.append(float(table[(dataset, pilot, delay, "WiFo")]["ap"]) -
                          float(table[(dataset, pilot, delay, "AR4")]["ap"]))
        axis.bar(range(3), values, color=["#535c68", "#1f6d9f", "#007a61"])
        axis.axhline(0, color="#555555", lw=.8)
        axis.set_title(f"{dataset} · {pilot} dB · Δ={delay}")
        axis.set_xticks(range(3), ["Stage 2", str(NEW_SEEDS[0]), str(NEW_SEEDS[1])], fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mask AP difference (points)")
    figure.suptitle("WiFo minus AR(4) across image–trajectory pairings", fontweight="bold")
    figure.savefig(output / "pairing_delta.png", dpi=180)


def generate(output, baseline_path):
    raw = read_csv(output / "evaluations.csv")
    baseline = {condition_key(row): row for row in read_csv(baseline_path)}
    mapping = {condition_key(row): row for row in raw if row["phase"] == "mapping"}
    pairs = {seed: {condition_key(row): row for row in raw if row["phase"] == "pairings" and int(row["pairing_seed"]) == seed}
             for seed in NEW_SEEDS}
    config = read_json(output / "run_config.json")
    calibration = read_json(output / "calibration.json")
    rankings = read_csv(output / "channel_importance.csv")
    if len(raw) != 25 or len(mapping) != 16 or any(len(rows) != 4 for rows in pairs.values()):
        raise ValueError("expected one replay, eight re-pairing evaluations and 16 mapping evaluations")
    figures(output, mapping, baseline, pairs, config["original_seed"])

    lines = ["# 阶段三 · 步骤 1：跨配对复现与零训练语义映射", "",
             "**实验范围：**完整 500 张 Cityscapes 验证图，冻结 SoM-MIMO C48 / WiFo Base；官方 QuaDRiGa D5/D17、宽带单流 MRT、固定 4-bit/QPSK，数据名义 SNR 15 dB。",
             "没有训练、静态分位数校准、新模块或远程推送。以相同冻结模型比较；Perfect CSI 只是参考，不把与它的 AP 差距解读成映射可回收的上限。", "",
             "## 1. 跨图像–轨迹配对", "",
             "两组新种子只重排阶段二的 500 条轨迹，导频噪声跟随原轨迹、数据 AWGN 保持原图像及物理 RE 顺序；各方法共享该配对。"
             "以 D17／10 dB／Δ=6 的原始 WiFo 为全验证集复跑检查，AP/AP50/MSE/BER 差值均为 0。", "",
             "| 数据 / 导频 / Δ | 配对种子 | AR(4) AP / AP50 | WiFo AP / AP50 | ΔAP（点） | AR(4) → WiFo 特征 MSE |",
             "|---|---:|---:|---:|---:|---:|"]
    pairing_deltas = []
    for dataset, pilot, delay in REPRESENTATIVE:
        for seed in (config["original_seed"], *NEW_SEEDS):
            table = baseline if seed == config["original_seed"] else pairs[seed]
            ar = table[(dataset, pilot, delay, "AR4")]
            wifo = table[(dataset, pilot, delay, "WiFo")]
            delta = float(wifo["ap"]) - float(ar["ap"])
            if seed in NEW_SEEDS:
                pairing_deltas.append(delta)
            lines.append(f"| {dataset} / {pilot} dB / {delay} | {seed} | {float(ar['ap']):.2f} / {float(ar['ap50']):.2f} | "
                         f"{float(wifo['ap']):.2f} / {float(wifo['ap50']):.2f} | {delta:+.2f} | "
                         f"{float(ar['feature_mse']):.6f} → {float(wifo['feature_mse']):.6f} |")
    count = sum(value > 0 for value in pairing_deltas)
    lines += ["", f"新配对上 WiFo 的 AP 优势在 **{count}/4** 个条件×种子组合中复现，差值范围为 "
                   f"{min(pairing_deltas):+.2f} 至 {max(pairing_deltas):+.2f} 点。"
                   "这些结果共用图像与轨迹池，是对绑定敏感性的检查，不是独立数据集重复、统计显著性或新轨迹分布保证。", "",
              "[配对曲线](pairing_delta.png) · [复跑误差](baseline_replay.json)", "",
              "## 2. 无标签重要度与预算", "",
              f"仅用 Cityscapes `train` 中固定抽取的 {len(calibration['images'])} 张图像，不读校准标注或验证标注。"
              "方差按图计算 48 个通道的空间方差后取均值。敏感度依次将一个通道替换为自身空间均值，"
              "测量相对无扰动重构的 FPN p2–p6 变化；各层 MSE 除以该层无扰动特征均方后等权平均。"
              "这是冻结解码器对单通道空间信息的敏感度代理，不是 mask AP 梯度。两种排序事先固定，验证集只做评估。", ""]
    rho = np.corrcoef([float(row["rank_variance"]) for row in rankings],
                      [float(row["rank_sensitivity"]) for row in rankings])[0, 1]
    overlap = len(set(calibration["channel_order"]["variance"][:10]) & set(calibration["channel_order"]["sensitivity"][:10]))
    lines += [f"两排序 Spearman 相关为 {rho:.3f}，前十通道重叠 {overlap}/10。"
              f"校准耗时 {calibration['seconds']:.1f} s，PyTorch 峰值预留 {calibration['peak_reserved_mib']:.0f} MiB。"
              " [通道分数](channel_importance.csv) · [校准清单](calibration.json)", "",
              "按每图预测的 MRT SNR 降序排列物理频点，把优先级高的 4-bit 特征值放在最好的频点对，"
              "同频点对跨多个 OFDM 符号填满。收发两端使用共享预测 CSI 和固定排名复原顺序，"
              "并列按频点索引排序；不增加映射信令 bits。共享预测状态的成本与阶段二一样并未另建模。"
              "每图 1,572,864 payload bits、786,432 个 QPSK 数据 RE、128 个另计量化边信息 bits；历史导频 D5/D17 分别为 3,072/8,192 RE。"
              "四个比较量对所有方法均相同；当前只重排，未增加功率、发送次数、量化精度或额外导频。", "",
              "## 3. 正式动态映射对照", "",
              "| 数据 / 导频 / Δ | 映射 | Mask AP | AP50 | 视觉特征 MSE | BER | 相对顺序映射 ΔAP |",
              "|---|---|---:|---:|---:|---:|---:|"]
    summaries = {method: [] for method in LABELS}
    for dataset in ("D5", "D17"):
        for pilot in (10, 15):
            for delay in (4, 6):
                original = baseline[(dataset, pilot, delay, "WiFo")]
                lines.append(f"| {dataset} / {pilot} dB / {delay} | 顺序 | {table_metrics(original)} | — |")
                for method, name in LABELS.items():
                    row = mapping[(dataset, pilot, delay, method)]
                    delta = {field: float(row[field]) - float(original[field]) for field in SUMMARY_FIELDS}
                    summaries[method].append(delta)
                    lines.append(f"| {dataset} / {pilot} dB / {delay} | {name} | {table_metrics(row)} | {delta['ap']:+.2f} |")
    lines += ["", "| 映射 | AP 改善数 | 平均 ΔAP（点） | ΔAP 范围 | 平均 ΔAP50（点） | 平均 ΔMSE |",
              "|---|---:|---:|---:|---:|---:|"]
    averages = {}
    for method, name in LABELS.items():
        values = summaries[method]
        deltas = [row["ap"] for row in values]
        wins = sum(value > 0 for value in deltas)
        averages[method] = mean(deltas)
        lines.append(f"| {name} | {wins}/8 | {averages[method]:+.2f} | {min(deltas):+.2f} 至 {max(deltas):+.2f} | "
                     f"{mean(row['ap50'] for row in values):+.2f} | {mean(row['feature_mse'] for row in values):+.6f} |")
    lines += ["", "[映射差值曲线](mapping_delta.png) · [所有实测与预算](evaluations.csv) · [配对/版本配置](run_config.json)", ""]
    if all(value <= 0 for value in averages.values()):
        lines += ["**结论：**两种零训练映射均未提供正的平均 AP 增益，不作为下一阶段默认映射。"
                  "保留顺序映射为主基线；切勿把幅度预测的高 SNR 直接等同于含相位误差后的实际 QPSK 可靠性。"]
    else:
        best = max(averages, key=averages.get)
        lines += [f"**结论：**{LABELS[best]}在这次固定原配对上有最高平均 AP 差值（{averages[best]:+.2f} 点）；"
                  "这是同一验证集上的描述性比较，未验证该映射在新配对上的增益。训练前应在独立开发切分测随机优先级对照，"
                  "分辨收益来自通道语义排序，还是仅来自频点分组与误码位置变化。"]
    peak = max(float(row["peak_reserved_mib"]) for row in raw)
    lines += ["", "## 4. 下一步：CA-MCE / CA-MCD 微调建议", "",
              f"本轮评估中 PyTorch 峰值预留 {peak:.0f} MiB；这是推理测量，**不是训练显存估计**。", "",
              "- **图像划分：**把上述 12 张及其序列隔离为无标签校准；其余 Cityscapes `train` 按城市/序列成组划分约 85% 训练、15% 开发。"
              "开发集选超参、早停、量化与映射，官方 500 张验证集只作锁定方案复核；它已用于本阶段，不宣称新的盲测。",
              "- **CSI 划分：**使源图像划分与 CSI 路径分别互斥。训练用有发布训练切分的 D1–D16（含 D5），开发用独立发布验证轨迹；"
              "D5 官方测试轨迹和 D17 留作报告，D17 不做调参；另留合成相干多 Rx 作为独立压力测试。按原始轨迹分组后再切时间窗。",
              "- **显存方案：**冻结 WiFo、检测主干和任务头；先离线缓存因果预测和冻结视觉特征。前两轮只训练小型 CA 适配器，"
              "用低分辨率语义 token，限制空频 token 数，batch=1、BF16 autocast、梯度累积 4–8，必要时对训练路径使用 activation checkpointing。"
              "任务头冻结但需要回传到适配器时，保留必要反传，不把整条接收支路放进 no-grad。",
              "- **显存验收：**在目标分辨率与最大 token 条件下实跑至少 20 个优化步，记录 PyTorch allocated/reserved 和整卡占用；"
              "先把本进程峰值预留控制在 10–12 GiB（按启动空闲显存再下调）。若超预算，先减 token 或启用 checkpoint，再降低裁剪分辨率。"
              "与冻结顺序 WiFo、AR(4) 共享发射/导频/训练预算，锁定超参后才报任务收益。"]
    (output / "stage3_step1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/stage3"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/stage2/02_fixed_link_cityscapes.csv"))
    args = parser.parse_args()
    generate(args.output, args.baseline)
