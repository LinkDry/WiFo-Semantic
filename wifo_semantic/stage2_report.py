"""Export the Stage 2 report from measured artifacts only."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


METHODS = ("Stale", "AR4", "WiFo", "Perfect")
COLORS = ("#bc4f16", "#1768a0", "#007a61", "#454545")


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot(rows, output, filename, title, metrics):
    figure = Figure(figsize=(10, 2.95 * len(metrics)), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(len(metrics), 2, squeeze=False)
    conditions = ((10, 4), (10, 6), (15, 4), (15, 6))
    for column, dataset in enumerate(("D5", "D17")):
        for row_index, (field, label, scale) in enumerate(metrics):
            axis = panels[row_index, column]
            axis.set_title(f"{dataset} — {label}")
            axis.grid(axis="y", alpha=.25)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xticks(range(4), [f"{pilot} dB / Δ{delay}" for pilot, delay in conditions])
            for method, color in zip(METHODS, COLORS):
                values = {(int(row["pilot_snr_db"]), int(row["delay"])): float(row[field]) * scale for row in rows
                          if row["dataset"] == dataset and row["method"] == method}
                axis.plot(range(4), [values.get(condition, float("nan")) for condition in conditions],
                          marker="o", color=color, label=method)
            if row_index == 0:
                axis.legend(frameon=False, fontsize=8)
    figure.suptitle(title, fontweight="bold")
    figure.savefig(output / filename, dpi=180)


def generate(output):
    vision = json.loads((output / "01_no_link_cityscapes.json").read_text(encoding="utf-8"))
    log = (output / "01_no_link_cityscapes.log").read_text(encoding="utf-8-sig")
    pure = re.search(r"Total inference pure compute time:.*?\(([0-9.]+) s / iter", log)
    loop = re.search(r"Total inference time:.*?\(([0-9.]+) s / iter", log)
    pure_label = f"{float(pure.group(1))*1000:.2f} ms" if pure else "未记录"
    loop_label = f"{float(loop.group(1))*1000:.2f} ms" if loop else "未记录"
    formal = output / "02_fixed_link_cityscapes.csv"
    formal_rows = load_csv(formal) if formal.exists() else []
    expected = {(dataset, str(pilot), str(delay), method) for dataset in ("D5", "D17")
                for pilot in (10, 15) for delay in (4, 6) for method in METHODS}
    paired = {(row["dataset"], row["pilot_snr_db"], row["delay"], row["method"]): row for row in formal_rows}
    complete = paired.keys() == expected and len(formal_rows) == len(expected) and all(
        int(row["images"]) == vision["images"] == 500 for row in formal_rows)
    manifest = output / "02_link_config.json"
    checkpoint = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    status = "固定链路端到端评估完成" if complete else f"正式链路已有 {len(paired)}/32 个完整评估组合"
    text = ["# 阶段二｜Cityscapes 与固定量化数字链路", "",
            f"**状态：无链路视觉基线完成；{status}。**", "",
            "## 1. 正式无链路基线", "",
            "| 图像数 | Mask AP | AP50 | 平均模型耗时/图 | 含读取和预测导出/图 | 全评估 | PyTorch 峰值已分配 / 预留 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
            f"| {vision['images']} | {vision['ap']:.2f} | {vision['ap50']:.2f} | {pure_label} | {loop_label} | "
            f"{vision['evaluation_s']:.1f} s | {vision['peak_allocated_mib']:.1f} / {vision['peak_reserved_mib']:.0f} MiB |", "",
            "原图和标注经工作目录内的目录联接只读访问，未复制文件。使用 Cityscapes 官方实例评分，"
            "R50-FPN 专用权重，RTX 5060 Ti 单卡 batch=1、FP32。单图耗时剔除前 5 张预热；全评估含最终 CPU 评分。"
            "此 AP 是本模型的无链路参考，不是不同 checkpoint 的理论上界。", "",
            "- [无链路原始 JSON](01_no_link_cityscapes.json) · [评估日志](01_no_link_cityscapes.log)", "",
            "## 2. 固定量化＋QPSK", ""]
    if checkpoint is not None:
        text += [f"官方 C48 checkpoint 已严格加载，SHA-256 `{checkpoint['checkpoint_sha256']}`。"
                 " [实验配置与配对索引](02_link_config.json)", ""]
    control = output / "02_quantized_no_error.json"
    if control.exists():
        result = json.loads(control.read_text(encoding="utf-8"))
        text += [f"同一 SoM-MIMO C48 的无误码量化对照（{result['images']} 图）："
                 f"Mask AP **{result['ap']:.2f}**，AP50 **{result['ap50']:.2f}**，"
                 f"视觉特征 MSE **{result['feature_mse']:.6f}**，全评估 {result['seconds']:.1f} s，"
                 f"峰值预留 {result['peak_reserved_mib']:.0f} MiB。 [原始指标](02_quantized_no_error.json)", ""]
    cached = output / "02_cached_control_verification.json"
    if cached.exists():
        check = json.loads(cached.read_text(encoding="utf-8"))
        if all(delta == 0.0 for delta in check["deltas"].values()):
            text += ["续跑复用同一 checkpoint 的发射特征，并在内存中计算匹配记录。500 张无误码量化对照的 "
                     "AP、AP50 和特征 MSE 与原始流程完全一致，两条流程均使用官方 AP 评分函数。 "
                     "[等价性实测](02_cached_control_verification.json)", ""]
    if formal_rows:
        if complete:
            text += ["8 个等权条件的均值：", "",
                     "| 方法 | Mask AP | AP50 | 视觉特征 MSE | BER |", "|---|---:|---:|---:|---:|"]
            for method in METHODS:
                subset = [row for row in formal_rows if row["method"] == method]
                average = {field: mean(float(row[field]) for row in subset)
                           for field in ("ap", "ap50", "feature_mse", "ber")}
                text.append(f"| {method} | {average['ap']:.2f} | {average['ap50']:.2f} | "
                            f"{average['feature_mse']:.6f} | {100*average['ber']:.4f}% |")
            text += ["", "逐条件结果：", ""]
        text += ["| 数据 | 导频 SNR | Δ | 方法 | Mask AP | AP50 | 特征 MSE | BER | 秒/图 | 峰值预留 MiB |",
                 "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
        for row in formal_rows:
            text.append(f"| {row['dataset']} | {row['pilot_snr_db']} | {row['delay']} | {row['method']} | "
                        f"{float(row['ap']):.2f} | {float(row['ap50']):.2f} | {float(row['feature_mse']):.6f} | "
                        f"{100*float(row['ber']):.2f}% | {float(row['seconds_model_and_link_per_image']):.4f} | "
                        f"{float(row['peak_reserved_mib']):.0f} |")
        plot(formal_rows, output, "02_fixed_link_curves.png", "Cityscapes — fixed SoM-MIMO codec", [("ap", "Mask AP", 1),
             ("ap50", "Mask AP50", 1), ("feature_mse", "Latent MSE", 1), ("ber", "Raw BER (%)", 100)])
        text += ["", "[正式四组结果与开销](02_fixed_link_cityscapes.csv) · [曲线](02_fixed_link_curves.png)"]
    elif checkpoint is None:
        text += ["官方 `SoM_MIMO_C48.pth` 的权重请求返回 **HTTP 401 / GatedRepo**，本地未找到授权副本。"
                 "因此没有正式的四组 Mask AP/AP50 或视觉潜变量 MSE。未用随机权重或无链路模型代替 SoM-MIMO checkpoint。", ""]
    else:
        text += ["正式条件的评分尚未写入结果表；以下合成基带预检不代表视觉 AP。", ""]
    if (output / "02_baseband_preflight.csv").exists():
        sample = load_csv(output / "02_baseband_preflight.csv")
        info = json.loads((output / "02_baseband_preflight.json").read_text(encoding="utf-8"))
        plot(sample, output, "02_baseband_preflight_curves.png", "Native CSI + synthetic latents — no AP measurement",
             [("ber", "Raw BER (%)", 100), ("feature_mse", "Synthetic latent MSE", 1)])
        text.extend(["", "### 基带预检：官方信道 × 合成特征（非视觉 AP）", "",
                     f"32 条配对轨迹，每个特征块 48×64×128；合成值经 `tanh`。32 个组合共 {info['seconds']:.1f} s，"
                     f"WiFo 推理进程峰值预留显存 {info['peak_reserved_mib']:.0f} MiB；无误码量化 MSE {info['perfect_quantizer_mse']:.6f}。", "",
                     "| 数据 / 导频 / Δ | Stale BER | AR4 BER | WiFo BER | Perfect BER | WiFo / AR4 合成 MSE |",
                     "|---|---:|---:|---:|---:|---:|"])
        for dataset in ("D5", "D17"):
            for pilot in (10, 15):
                for delay in (4, 6):
                    values = {row["method"]: row for row in sample if row["dataset"] == dataset
                              and int(row["pilot_snr_db"]) == pilot and int(row["delay"]) == delay}
                    rates = " | ".join(f"{100*float(values[tag]['ber']):.2f}%" for tag in METHODS)
                    text.append(f"| {dataset} / {pilot} dB / {delay} | {rates} | {float(values['WiFo']['feature_mse']):.5f} / "
                                f"{float(values['AR4']['feature_mse']):.5f} |")
        text += ["", "[预检 CSV](02_baseband_preflight.csv) · [预检曲线](02_baseband_preflight_curves.png)"]
    if (output / "02_som_structure_smoke.json").exists():
        structure = json.loads((output / "02_som_structure_smoke.json").read_text(encoding="utf-8"))
        text += ["", f"另用随机初始化的原版 SoM-MIMO 结构验证一张真实图的编码／解码形状：冷启动前向 "
                 f"{structure['seconds']:.2f} s，峰值预留 {structure['peak_reserved_mib']:.0f} MiB。"
                 "这是代码接线测试，不测精度。见 [结构记录](02_som_structure_smoke.json)。"]
    text += ["", "### 预算与实验边界", "",
             "- 所有分支等功率、共用 15 dB 名义数据 SNR、配对导频噪声和发射负载。MCE/MCD 使用相同的固定参考条件，"
             "CSI 只改变 MRT。Perfect CSI 是拥有真实未来 CSI 的 oracle，而不是可部署的同信息预算方法。",
             "- 393,216 个值／图，对应 1,572,864 bit 固定 4-bit 负载、786,432 个 QPSK 数据 RE；D5/D17 分别需要 12,288/24,576 个 OFDM 符号，均无填充。"
             "另单列均值、标准差、归一化最值共 128 bit／图，假设无错传递，未包含在数据 RE。",
             "- 若每个 CSI 快照对所有发射端口、所有实验频点使用正交导频，历史预算为 D5 3,072、D17 8,192 pilot RE／图；"
             "两端共享预测 CSI，未仿真反馈、辅助信息编码、CP 或导频复用。",
             "- 每图采用决策后第 4/6 帧的 CSI 回放整个图像负载；相同回放口径用于四种方法。"
             "这不是完整包期间的高动态信道仿真，也不构成实时时延结论。", "", "## 3. 下游结论", ""]
    if complete:
        quality = ("ap", "ap50", "ber", "feature_mse")
        deltas = {key[:3]: {field: float(row[field]) - float(paired[(*key[:3], "AR4")][field])
                            for field in quality} for key, row in paired.items() if key[3] == "WiFo"}
        count_ber = sum(row["ber"] < 0 for row in deltas.values())
        count_both = sum(row["ber"] < 0 and row["ap"] > 0 for row in deltas.values())
        count_all = sum(row["ber"] < 0 and row["ap"] > 0 and row["ap50"] > 0 and row["feature_mse"] < 0
                        for row in deltas.values())
        avg_ap = mean(row["ap"] for row in deltas.values())
        text += [f"WiFo 相对 AR(4) 在 {count_ber}/8 个条件下降低 BER，在 {count_both}/8 个条件下同时降低 BER 并提高 Mask AP。"
                 f"四项指标同向改善的条件为 {count_all}/8。平均 Mask AP 差值为 {avg_ap:+.2f} 点。"
                 "统计范围为同一验证集和一次固定图像–轨迹配对。", "",
                 "| 数据 / 导频 / Δ | WiFo − AR4 Mask AP（点） | AP50（点） | BER（百分点） | 视觉特征 MSE |",
                 "|---|---:|---:|---:|---:|"]
        for (dataset, pilot, delay), row in deltas.items():
            text.append(f"| {dataset} / {pilot} dB / {delay} | {row['ap']:+.2f} | {row['ap50']:+.2f} | "
                        f"{100*row['ber']:+.2f} | {row['feature_mse']:+.6f} |")
        text += ["", f"正式条件的 PyTorch 峰值预留显存为 {max(float(row['peak_reserved_mib']) for row in formal_rows):.0f} MiB。"
                 "各组合耗时记录在 CSV 中；续跑路径不含重复的发射端视觉编码，不宜用这两类耗时直接比较 CSI 方法。"]
    elif checkpoint is not None:
        text += ["待 32 个组合均完成后判断 BER 是否传到 Mask AP；不从部分组合外推。"]
    else:
        text += ["未测到使用官方 SoM-MIMO 权重的四组视觉结果，**不能判断 WiFo 的低 BER 是否传到 Mask AP**。"
                 "提供授权的 C48 本地路径（`--checkpoint`）后运行正式入口。暂不接入静态风险校准或 CA-MCE/MCD。"]
    (output / "stage2_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/stage2"))
    generate(parser.parse_args().output)
