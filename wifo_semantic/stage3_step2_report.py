"""Report random-priority and CA-MCE/CA-MCD measurements separately."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .overnight import write_csv
from .stage3_step1 import RANDOM_PRIORITY_SEEDS, condition_key, read_csv, read_json, validate_result


CONDITIONS = tuple((data, pilot, delay) for data in ("D5", "D17") for pilot in (10, 15) for delay in (4, 6))
FIELDS = ("ap", "ap50", "feature_mse", "ber")
LABELS = {"sequence": "顺序", "random": "随机优先级", "variance": "通道方差", "sensitivity": "FPN 敏感度"}


def index(path):
    rows = read_csv(path)
    result = {condition_key(row): row for row in rows}
    return result


def summarize_random(stage2, stage3, random_dir):
    sequence = index(stage2 / "02_fixed_link_cityscapes.csv")
    ranked = index(stage3 / "evaluations.csv")
    source = read_csv(random_dir / "evaluations.csv")
    random = {condition_key(row): row for row in source}
    wanted = {(*key, f"Random-{seed}") for key in CONDITIONS for seed in RANDOM_PRIORITY_SEEDS}
    if random.keys() != wanted or len(source) != len(wanted):
        raise ValueError("random ablation requires exactly three complete 500-image scores per condition")
    rows = []
    for dataset, pilot, delay in CONDITIONS:
        key = (dataset, pilot, delay)
        masks = [random[(*key, f"Random-{seed}")] for seed in RANDOM_PRIORITY_SEEDS]
        base = sequence[(*key, "WiFo")]
        for row in masks:
            validate_result(row, base)
        for method in LABELS:
            values = masks if method == "random" else [base if method == "sequence" else ranked[(*key, method)]]
            rows.append(dict(dataset=dataset, pilot_snr_db=pilot, delay=delay, method=method, seeds=len(values),
                             **{field: mean(float(row[field]) for row in values) for field in FIELDS},
                             ap_seed_std=stdev(float(row["ap"]) for row in values) if method=="random" else ""))
    return rows, sequence, ranked


def plot(output, random_rows, adapted=None):
    lookup = {condition_key(row): row for row in random_rows}
    figure = Figure(figsize=(10.5, 5.4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    positions = np.arange(len(CONDITIONS))
    for panel, field, title in zip(axes, ("ap", "ap50"), ("Mask AP", "Mask AP50"), strict=True):
        for method, label, color in (("random", "Random (3 seeds)", "#706382"), ("variance", "Variance", "#36658c"),
                                     ("sensitivity", "FPN sensitivity", "#008065"), ("adapter", "CA-MCE/CA-MCD", "#be5c25")):
            if method == "adapter" and adapted is None:
                continue
            values = [float((adapted[(*key, "CA-MCE/CA-MCD")] if method == "adapter" else lookup[(*key, method)])[field]) -
                      lookup[(*key, "sequence")][field] for key in CONDITIONS]
            panel.plot(positions, values, marker="o", lw=1.5, label=label, color=color)
        panel.axhline(0, color="#555555", ls="--", lw=.9)
        panel.axvline(3.5, color="#dddddd", lw=1)
        panel.set_ylabel(f"Δ {title} (points)")
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y", alpha=.23)
    axes[0].legend(ncols=2, fontsize=8, frameon=False)
    axes[1].set_xticks(positions, [f"{dataset}\n{pilot} dB / Δ{delay}" for dataset, pilot, delay in CONDITIONS], fontsize=8)
    figure.suptitle("Cityscapes: improvement over sequential WiFo", fontsize=13, fontweight="bold")
    figure.savefig(output / "priority_and_alignment.png", dpi=180)


def generate(output, stage2, stage3, random_dir, adapter_dir):
    output.mkdir(parents=True, exist_ok=True)
    rows, reference, ranked = summarize_random(stage2, stage3, random_dir)
    table = {condition_key(row): row for row in rows}
    write_csv(output / "random_control_comparison.csv", rows)
    adapter_csv = adapter_dir / "evaluations.csv"
    adapted = index(adapter_csv) if adapter_csv.exists() else None
    if adapted is not None:
        if adapted.keys() != {(*key, "CA-MCE/CA-MCD") for key in CONDITIONS}:
            raise ValueError("incomplete adapter evaluation")
        for key in CONDITIONS:
            validate_result(adapted[(*key, "CA-MCE/CA-MCD")], ranked[(*key, "sensitivity")])
    plot(output, rows, adapted)
    effect_a = [table[(*key, "random")]["ap"] - table[(*key, "sequence")]["ap"] for key in CONDITIONS]
    effect_b = [table[(*key, "sensitivity")]["ap"] - table[(*key, "random")]["ap"] for key in CONDITIONS]
    text = ["# 阶段三：随机优先级对照与 CA-MCE/CA-MCD 微调", "",
            "## 随机优先级对照", "",
            "D5/D17、导频 SNR 10/15 dB、Δ=4/6，每个结果使用 500 张 Cityscapes 验证图。随机种子 71、83、109；"
            "每个种子随机排列 48 个通道，其余与两种重要度方法完全相同，包括按预测 SNR 排频点、频点对分组、"
            "量化、图像–轨迹配对和噪声。均值为三个完整数据集 AP 的等权平均，不是合并检测框重算。", "",
            "| 信道 / 导频 / Δ | 顺序 AP | 随机 AP（均值 ± 种子 SD） | 方差 AP | FPN 敏感度 AP | 随机 − 顺序 | FPN − 随机 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for key, reorder, semantic in zip(CONDITIONS, effect_a, effect_b, strict=True):
        dataset, pilot, delay = key
        random = table[(*key, "random")]
        text.append(f"| {dataset} / {pilot} dB / {delay} | {table[(*key, 'sequence')]['ap']:.2f} | "
                    f"{random['ap']:.2f} ± {random['ap_seed_std']:.2f} | {table[(*key, 'variance')]['ap']:.2f} | "
                    f"{table[(*key, 'sensitivity')]['ap']:.2f} | {reorder:+.2f} | {semantic:+.2f} |")
    text += ["", "| 方法（8 条件等权） | Mask AP | AP50 | 真实特征 MSE | BER |",
             "|---|---:|---:|---:|---:|"]
    for method, name in LABELS.items():
        averages = {field: mean(table[(*key, method)][field] for key in CONDITIONS) for field in FIELDS}
        text.append(f"| {name} | {averages['ap']:.2f} | {averages['ap50']:.2f} | "
                    f"{averages['feature_mse']:.6f} | {averages['ber']*100:.3f}% |")
    text += ["", f"**增益分解：**频点分组和随机通道顺序相对顺序映射的平均差值为 **{mean(effect_a):+.2f} AP 点**；"
             f"在相同频点机制下，FPN 敏感度排序相对随机均值额外 **{mean(effect_b):+.2f} 点**，"
             f"在 {sum(value>0 for value in effect_b)}/8 个条件超过随机均值。"
             "第一项估计整套重排机制的效应，不能再单独拆分频点对分组与交织；三次随机顺序不足以作显著性判断。", "",
             "[逐条件全指标](random_control_comparison.csv) · [差值曲线](priority_and_alignment.png)", "",
             "## 轻量适配器", ""]
    smoke_file = adapter_dir / "smoke_epoch.json"
    if smoke_file.exists():
        smoke = read_json(smoke_file)
        manifest = read_json(adapter_dir / "train_config.json")
        text += [f"**全分辨率显存冒烟：**1 epoch、{smoke['images']} 张、{smoke['updates']} 次更新；batch=1、BF16、"
                 f"梯度累积 {manifest['grad_accumulation']}。耗时 {smoke['seconds']:.1f} s，PyTorch 峰值已分配/预留 "
                 f"{smoke['peak_allocated_mib']:.0f}/{smoke['peak_reserved_mib']:.0f} MiB；采样整卡峰值 {smoke['device_sample_peak_mib']:.0f} MiB。", ""]
    if adapted is None:
        text += ["正式 8 条件微调对照尚未完成。", ""]
    else:
        choice = read_json(adapter_dir / "selection.json")
        trace = read_csv(adapter_dir / "training.csv")
        train_cities = sorted({name.split('_', 1)[0] for name in manifest["train_images"]})
        dev_cities = sorted({name.split('_', 1)[0] for name in manifest["dev_images"]})
        text += [f"仅更新 **{manifest['parameters']:,}** 个潜变量适配器参数。固定 FPN 敏感度映射、WiFo 和原 SoM-MIMO 的 encoder/decoder、"
                 "FPN/Mask R-CNN；收发端以发送方可得到的预测 SNR 为条件，历史导频后不再观察真实 CSI。训练前向使用真实 H 和"
                 " WiFo 预测误差、4-bit 硬量化与 QPSK，反向用 STE；监督来自冻结解码器的无损 FPN 蒸馏，并未使用 mask 标签或训练检测头。"
                 "适配器直接支持变长 K；D1/D5 为 128/64，测试 D17 为 32，D17 未参与训练或选模。", "",
                 f"图像从校准城市之外分组抽取：训练 {len(manifest['train_images'])} 张（{', '.join(train_cities)}），"
                 f"开发 {len(manifest['dev_images'])} 张（{', '.join(dev_cities)}）；正式验证仍是同一 500 张。"
                 f"共训练 {manifest['epochs']} 个短 epoch，仅按开发集蒸馏目标选取 epoch {choice['selected_epoch']}："
                 f"{choice['identity_dev_objective']:.5f} → {choice['dev_objective']:.5f}。", "",
                 f"正式训练各 epoch 的最大 PyTorch 预留显存 {max(float(row['peak_reserved_mib']) for row in trace if row['split']=='train'):.0f} MiB。"
                 "与同一 FPN 敏感度优先级对照共享功率、数据 RE、导频和边信息预算。Perfect CSI 仍用阶段二相同固定 C48 的参考，不是此适配器的理论上界。", "",
                 "| 信道 / 导频 / Δ | 零训练 FPN AP / AP50 | 轻量适配器 AP / AP50 | ΔAP | Perfect CSI AP / AP50 | 零训练 → 适配器 MSE |",
                 "|---|---:|---:|---:|---:|---:|"]
        effects = []
        mse_changes = []
        for key in CONDITIONS:
            dataset, pilot, delay = key
            zero = ranked[(*key, "sensitivity")]
            trained = adapted[(*key, "CA-MCE/CA-MCD")]
            perfect = reference[(*key, "Perfect")]
            delta = float(trained["ap"]) - float(zero["ap"])
            effects.append(delta)
            mse_changes.append(float(trained["feature_mse"]) - float(zero["feature_mse"]))
            text.append(f"| {dataset} / {pilot} dB / {delay} | {float(zero['ap']):.2f} / {float(zero['ap50']):.2f} | "
                        f"{float(trained['ap']):.2f} / {float(trained['ap50']):.2f} | {delta:+.2f} | "
                        f"{float(perfect['ap']):.2f} / {float(perfect['ap50']):.2f} | "
                        f"{float(zero['feature_mse']):.6f} → {float(trained['feature_mse']):.6f} |")
        text += ["", f"**任务结论：**相对零训练 FPN 映射，微调平均 ΔAP 为 **{mean(effects):+.2f} 点**，"
                 f"在 **{sum(effect>0 for effect in effects)}/8** 个条件上提高。"
                 f"视觉特征 MSE 在 {sum(change<0 for change in mse_changes)}/8 个条件下降，均值变化 {mean(mse_changes):+.6f}。"
                 "这是单次轻量微调和固定验证配对；开发特征损失的降低不必然对应实例分割 AP 提高。", ""]
        if mean(effects) <= 0:
            text += ["建议保留零训练 FPN 敏感度映射作为主方法。本次适配器证明变长输入和显存预算可行，"
                     "但未带来额外任务收益。如继续训练，应先在开发城市上选任务相关目标，避免用验证集反复调参。", ""]
    text += ["本轮仍是按图像固定未来信道快照回放，不能据此宣称完整时变包传输、独立跨数据域显著性或多流 MIMO 增益。"]
    (output / "stage3_step2_report.md").write_text("\n".join(text)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/stage3-step2"))
    parser.add_argument("--stage2", type=Path, default=Path("runs/stage2"))
    parser.add_argument("--stage3", type=Path, default=Path("runs/stage3"))
    parser.add_argument("--random", type=Path, default=Path("runs/stage3-random"))
    parser.add_argument("--adapter", type=Path, default=Path("runs/stage3-adapter"))
    args = parser.parse_args()
    generate(args.output, args.stage2, args.stage3, args.random, args.adapter)
