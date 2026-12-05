"""Archive complete Stage 5 CSVs and draw the two Chinese publication figures."""

import argparse
import os
from pathlib import Path
import shutil
from statistics import mean
from math import isfinite

from generate_paper_figures_cn import COLORS, ROOT, canvas, configure_fonts, grid, save, series
from wifo_semantic.stage3_step1 import read_csv, read_json
from wifo_semantic.stage5 import METHODS, REPLICATE_SEEDS, SIZES, SNRS, SUMMARY_METHODS, ranking_correlation, summarize_snr
from wifo_semantic.stage4 import METRICS, check_budget


FILES = ('config.json', 'runtime.json', 'evaluations.csv', 'data_snr_summary.csv',
         'calibration_stability.csv', 'calibration_rankings.csv', 'channel_sensitivity.csv', 'bit_mapping.csv')
FIG6 = 'fig6_data_snr_robustness'
FIG7 = 'fig7_calibration_stability_and_distribution'
LABELS = {'Stale': '过时 CSI', 'AR4': 'AR(4)', 'WiFo': 'WiFo 顺序', 'Random': '三种子随机',
          'FPN': 'WiFo + FPN', 'Perfect': 'Perfect CSI'}


def fig6(rows, output):
    figure, axis = canvas(91)
    figure.subplots_adjust(left=.105, right=.975, bottom=.17, top=.77)
    handles = []
    for method in SUMMARY_METHODS:
        values = [float(row['ap']) for row in rows if row['method'] == method]
        if method == 'Perfect':
            handle, = axis.plot(SNRS, values, color=COLORS['stale'], linestyle='--', marker='v',
                                markerfacecolor='white', markersize=4.6, linewidth=1.17, label=LABELS[method])
        else:
            handle = series(axis, SNRS, values, method)
        handles.append(handle)
    figure.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(.53, .985),
                  frameon=False, columnspacing=1.5, handlelength=2.5)
    axis.set(xlabel='名义数据 SNR（dB）', ylabel='掩码平均精度（Mask AP）', xticks=SNRS, xlim=(4.1, 20.9))
    grid(axis)
    save(figure, output, FIG6)


def fig7(distribution, stability, output):
    figure, (left, right) = canvas(84, ncols=2)
    figure.subplots_adjust(left=.101, right=.902, bottom=.19, top=.78, wspace=.43)
    for axis, title in ((left, '(a) 通道敏感度分布'), (right, '(b) 标定规模与稳定性')):
        axis.text(0, 1.22, title, transform=axis.transAxes, va='bottom', ha='left', fontsize=9.5, color=COLORS['ink'])
        grid(axis)
    left.bar([int(row['rank']) for row in distribution], [float(row['sensitivity']) for row in distribution],
             color=COLORS['fpn'], width=.78)
    left.set(xlabel='通道敏感度排名', ylabel='归一化 FPN 重构敏感度', xlim=(.1, 48.9), xticks=(1, 12, 24, 36, 48))
    left.ticklabel_format(axis='y', style='sci', scilimits=(-2, -2), useMathText=True)
    nested = [next(row for row in stability if row['subset'] == f'n{size}') for size in SIZES]
    replicas = [row for row in stability if row['subset'].startswith('rep')]
    xs = list(range(len(SIZES)))
    ap = [float(row['ap']) for row in nested]
    rho = [float(row['spearman']) for row in nested]
    extra_ap = [float(row['ap']) for row in replicas]
    extra_rho = [float(row['spearman']) for row in replicas]
    first, = right.plot(xs, ap, '-o', color=COLORS['fpn'], markersize=4, linewidth=1.4, label='Mask AP')
    secondary = right.twinx()
    secondary.spines[:].set_visible(False)
    second, = secondary.plot(xs, rho, '--s', color=COLORS['wifo'], markerfacecolor='white',
                             markersize=4, linewidth=1.25, label='Spearman ρ')
    replicate_positions = (1.82, 2.12, 2.32)
    right.plot(replicate_positions, extra_ap, 'o', fillstyle='none', color=COLORS['fpn'], markersize=4, linestyle='none')
    secondary.plot(replicate_positions, extra_rho, 's', fillstyle='none', color=COLORS['wifo'], markersize=4, linestyle='none')
    right.set(xlabel='无标签标定样本数', ylabel='Mask AP', xticks=xs, xticklabels=SIZES, xlim=(-.28, 4.28),
              ylim=(min(ap+extra_ap)-.2, max(ap+extra_ap)+.2))
    secondary.set(ylabel='Spearman ρ', yticks=(.95, .96, .97, .98, .99, 1.00), ylim=(.947, 1.006))
    secondary.tick_params(direction='out', length=3, width=.6)
    right.legend(handles=[first, second], loc='lower left', bbox_to_anchor=(-.025, 1.01), ncol=2,
                 fontsize=8, frameon=False, borderaxespad=0, columnspacing=.8, handlelength=1.65)
    save(figure, output, FIG7)


def result_tables(source):
    runs = read_csv(source/'evaluations.csv')
    calibration = read_csv(source/'calibration_stability.csv')
    rankings = read_csv(source/'calibration_rankings.csv')
    distribution = read_csv(source/'channel_sensitivity.csv')
    bits = read_csv(source/'bit_mapping.csv')
    summary = read_csv(source/'data_snr_summary.csv')
    config, runtime = (read_json(source/name) for name in ('config.json', 'runtime.json'))
    for row in runs:
        check_budget(row, 48, 'D17')
    if tuple(map(len, (runs, calibration, rankings, distribution, bits, summary))) != (45, 8, 384, 48, 4, 24):
        raise ValueError('Stage 5 results are incomplete')
    key = lambda row: (row['experiment'], int(row['data_snr_db']), row['variant'])
    indexed = {key(row): row for row in runs}
    subsets = [*(f'n{size}' for size in SIZES), *(f'rep{seed}' for seed in REPLICATE_SEEDS)]
    expected = {('check', 15, 'FPN-replay'),
                *(('A', snr, method) for snr in SNRS for method in METHODS),
                *(('B', 15, subset) for subset in subsets),
                *(('C', snr, f'MSB-{side}') for snr in (10, 15) for side in ('weaker', 'stronger'))}
    if set(indexed) != expected or not all(isfinite(float(row[field])) for row in runs for field in METRICS):
        raise ValueError('missing or invalid Stage 5 metrics')
    for row in bits:
        if row != indexed[key(row)]:
            raise ValueError('bit mapping table differs from raw results')
        if row['variant']=='MSB-weaker' and any(row[field] != indexed['A', int(row['data_snr_db']), 'FPN'][field] for field in METRICS):
            raise ValueError('MSB-weaker reference must be the paired A/FPN result')
    reference = [int(row['channel']) for row in distribution]
    previous = [float(row['sensitivity']) for row in distribution]
    if previous != sorted(previous, reverse=True) or [int(row['rank']) for row in distribution] != list(range(1, 49)):
        raise ValueError('default sensitivity distribution is not correctly ordered')
    if {row['subset'] for row in calibration} != set(subsets):
        raise ValueError('missing calibration subsets')
    for row in calibration:
        subset = row['subset']
        ranking = [int(item['channel']) for item in rankings if item['subset']==subset]
        if float(row['spearman']) != ranking_correlation(reference, ranking) or any(
                row[field] != indexed['B', 15, subset][field] for field in METRICS):
            raise ValueError('calibration statistics differ from ranking or raw metrics')
    derived = summarize_snr([row for row in runs if row['experiment']=='A'])
    for archived, current in zip(summary, derived, strict=True):
        if archived != {field: str(value) for field, value in current.items()}:
            raise ValueError('A summary differs from underlying measurements')
    return summary, calibration, distribution, bits, runs, config, runtime


def report(results, output, figures):
    summary, stability, distribution, bits, runs, config, runtime = results
    lookup = {(int(row['data_snr_db']), row['method']): row for row in summary}
    differences = {method: [float(lookup[snr, 'FPN']['ap'])-float(lookup[snr, method]['ap']) for snr in SNRS]
                   for method in ('AR4','WiFo','Random','Perfect')}
    order = {row['subset']: row for row in stability}
    replicas = [row for row in stability if row['subset'].startswith('rep')]
    paths = [Path(os.path.relpath(figures, output)).as_posix()+'/'+name for name in (FIG6, FIG7)]
    text = [
        '# 第五阶段：论文增强实验（纯推理）', '',
        '统一条件：冻结 C48 SoM-MIMO 与 WiFo Base；D17（3.5 GHz 未见载频），Δ=6（3 ms），历史导频 SNR 10 dB，Cityscapes 验证集 500 张。',
        '固定阶段二的图像–信道配对、导频噪声与每图数据噪声随机种子；扫描数据 SNR 时只缩放同一标准复高斯噪声，不变更 MCE/MCD 的固定参考条件。',
        '各组每图均为 1,572,864 bit 量化载荷、786,432 个 QPSK 数据资源单元、8,192 个历史导频资源单元（原预算口径）、128 bit 量化元数据，无填充及新增映射索引。',
        f'单卡 {config["device"]}；PyTorch 分配器上限 {runtime["allocator_cap_mib"]:.0f} MiB；新推理评估的峰值预留 {runtime["peak_case_reserved_mib"]:.0f} MiB。全程不更新权重。', '',
        '## A：数据 SNR 扫描', '',
        '| 数据 SNR（dB） | 方法 | Mask AP | AP50 | BER（%） |', '|---:|---|---:|---:|---:|',
    ]
    for row in summary:
        text.append(f'| {row["data_snr_db"]} | {LABELS[row["method"]]} | {float(row["ap"]):.3f} | {float(row["ap50"]):.3f} | {100*float(row["ber"]):.5f} |')
    for method, values in differences.items():
        text.append(f'- 由 5、10、15、20 dB 依次计算，FPN 相对 {LABELS[method]} 的 Mask AP 差值为 '+ '、'.join(f'{value:+.2f}' for value in values)+' 点。')
    fpn_ap = [float(lookup[snr, 'FPN']['ap']) for snr in SNRS]
    fpn_ber = [100*float(lookup[snr, 'FPN']['ber']) for snr in SNRS]
    text.append(f'- 四档 FPN Mask AP 范围为 {min(fpn_ap):.2f}～{max(fpn_ap):.2f}。端点间 BER 从 '
                f'{fpn_ber[0]:.3f}% 变为 {fpn_ber[-1]:.3f}%；高 SNR 下仍有非零误码，不宜把性能瓶颈单独归于数据 AWGN。')
    replay = next(row for row in runs if row['experiment']=='check')
    text += ['', f'15 dB 主表复用锁定正式结果；另外原样复跑默认 FPN，差值（复跑 − 锁定）：Mask AP '
             f'{float(replay["ap"])-float(lookup[15,"FPN"]["ap"]):+.6f} 点、AP50 '
             f'{float(replay["ap50"])-float(lookup[15,"FPN"]["ap50"]):+.6f} 点、BER '
             f'{float(replay["ber"])-float(lookup[15,"FPN"]["ber"]):+.3g}。',
             '随机重排为 71、83、109 三次完整评估的算术平均，未混合框或掩码；种子级结果和 AP 标准差见 CSV。', '',
             f'图 6：[PNG]({paths[0]}.png) · [PDF]({paths[0]}.pdf)', '',
             '## B：标定稳健性与通道敏感度分布', '',
             '样本全部来自训练集，只读取图像。规模扫描用嵌套抽样：4、8 图从已锁定 12 图逐步扩展，24、48 图在默认 12 图外加样本；另三组 12 图分别按各自种子无放回抽样（不同组允许有重叠）。稳定排序相同时按通道索引破同分。',
             'Spearman ρ 衡量 48 通道名次与默认排序的一致性；默认组 ρ=1 是自比，不是独立验证。敏感度为逐图、逐 FPN 层归一化重构 MSE 均值，不是概率。', '',
             '| 子集 | 样本量 | 种子 | Spearman ρ | Mask AP | 相对默认（点） | AP50 | BER（%） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in stability:
        title = '默认' if row['subset']=='n12' else ('独立 12 图重抽' if row['subset'].startswith('rep') else '嵌套扫描')
        text.append(f'| {title} | {row["sample_count"]} | {row["seed"]} | {float(row["spearman"]):.4f} | {float(row["ap"]):.3f} | '
                    f'{float(row["ap_delta"]):+.3f} | {float(row["ap50"]):.3f} | {100*float(row["ber"]):.5f} |')
    top = sum(float(row['fraction_of_total']) for row in distribution[:12])
    bottom = sum(float(row['fraction_of_total']) for row in distribution[-12:])
    ratios = float(distribution[0]['sensitivity']) / float(distribution[-1]['sensitivity'])
    text += ['', f'- 默认 12 图排序中，前 12 通道贡献敏感度总量的 {top:.1%}，末 12 通道为 {bottom:.1%}，最高与最低相差 {ratios:.1f} 倍。',
             f'- 三组独立重抽的 12 图排序，ρ 范围 {min(float(row["spearman"]) for row in replicas):.3f}～{max(float(row["spearman"]) for row in replicas):.3f}，'
             f'Mask AP 均值 {mean(float(row["ap"]) for row in replicas):.2f}、范围 '
             f'{min(float(row["ap"]) for row in replicas):.2f}～{max(float(row["ap"]) for row in replicas):.2f}；默认 12 图为 {float(order["n12"]["ap"]):.2f}。',
             f'- 嵌套扫描中，48 图相对默认 12 图的 Mask AP 差值为 {float(order["n48"]["ap_delta"]):+.2f} 点。'
             '每个样本量仅报告一条嵌套路径，不把这条曲线解释为普适最优样本规模；未按验证 AP 回选排序。', '',
             f'图 7：[PNG]({paths[1]}.png) · [PDF]({paths[1]}.pdf)。右图实线/虚线分别为嵌套扫描的 AP/ρ，12 图附近横向错开的无连线标记为三组重抽。', '',
             '## C：频点对内比特映射', '',
             '原实现将每个 4-bit 字按移位顺序 `[0, 2]` 拆分，并发到降序排序的相邻两频点。因此默认 LSB（低 2 位）在预测 SNR 较高侧，MSB（高 2 位）在较低侧；新对照仅把顺序换成 `[2, 0]`，接收逆操作同步。预测质量秩不保证真实链路质量秩。', '',
             '| 数据 SNR（dB） | MSB → 较低 SNR：AP / AP50 / BER | MSB → 较高 SNR：AP / AP50 / BER | AP 差值（点） |',
             '|---:|---:|---:|---:|']
    gains = []
    for snr in (10,15):
        subset = {row['variant']:row for row in bits if int(row['data_snr_db'])==snr}
        low, high = (subset[f'MSB-{side}'] for side in ('weaker','stronger'))
        delta = float(high['ap'])-float(low['ap'])
        gains.append(delta)
        def display(row):
            return f'{float(row["ap"]):.3f} / {float(row["ap50"]):.3f} / {100*float(row["ber"]):.5f}%'
        text.append(f'| {snr} | {display(low)} | {display(high)} | {delta:+.3f} |')
    if min(gains) > 0:
        observation = '两个测试点的 Mask AP 均提高'
    elif max(gains) < 0:
        observation = '两个测试点的 Mask AP 均下降'
    else:
        observation = '两个测试点未观察到一致的正增益'
    text += ['', f'{observation}。这是仅在固定 D17 条件下的成对干预，不能推广为所有信道的默认位序。'
             'BER 对所有位等权，Mask AP 同时受错误位权和语义通道位置影响，不能从总体 BER 单独推断任务增益。', '',
             '## 复现与归档', '',
             '- `evaluations.csv` 含逐条件及逐随机种子指标、预算、耗时与来源；`data_snr_summary.csv` 为六方案汇总。',
             '- `calibration_stability.csv`、`calibration_rankings.csv`、`channel_sensitivity.csv` 记录排序、分数及验证集指标；`bit_mapping.csv` 为两档 SNR 的对照。',
             '- `config.json` 记录检查点和输入文件摘要、固定种子及标定样本 ID。未归档权重、原图、标注、逐图潜变量或信道缓存。',
             '- 只读复用本地阶段二潜变量与官方源数据，运行 `python -m wifo_semantic.stage5`。如路径不同，可用 `--help` 查看参数。',
             '- 从归档重绘：`python scripts/generate_stage5_figures.py --source results/stage5_enhancements`。', '']
    (output/'stage5_report.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'runs/stage5')
    parser.add_argument('--output', type=Path, default=ROOT/'results/stage5_enhancements')
    parser.add_argument('--figures', type=Path, default=ROOT/'results/paper_figures_cn')
    args = parser.parse_args()
    tables = result_tables(args.source)
    for folder in (args.output, args.figures):
        folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if args.source.resolve() != args.output.resolve():
            shutil.copyfile(args.source/name, args.output/name)
    configure_fonts('SimHei', 'Times New Roman')
    fig6(tables[0], args.figures)
    fig7(tables[2], tables[1], args.figures)
    report(tables, args.output, args.figures)


if __name__ == '__main__':
    main()
