"""Generate the Chinese decision report and companion figures from exported tables."""

from collections import defaultdict
import csv
import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


PALETTE = {"Stale": "#b04518", "AR4": "#236599", "WiFo": "#008065", "Perfect": "#454545",
           "WiFo_legacy": "#944293", "WiFo_axis_only": "#bd8616"}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def rms_db(value):
    return 10 * np.log10(max(float(value), 1e-30))


def percent(value):
    return float(value) * 100


def all_better(row):
    return float(row['hi_nmse']) < 0 and float(row['lo_sinr_db']) > 0 and float(row['hi_ber']) < 0


def curves(path, title, panels, label, *, cols=3):
    figure = Figure(figsize=(11.6, 2.75 * ((len(panels) + cols - 1) // cols) + .65), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots((len(panels) + cols - 1) // cols, cols, squeeze=False).flat
    figure.suptitle(title, fontweight='bold')
    for axis, (name, lines) in zip(axes, panels):
        axis.set_title(name, fontsize=10)
        axis.set_xlabel('Forecast horizon (snapshots)', fontsize=8)
        axis.set_ylabel(label, fontsize=8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.25)
        axis.tick_params(labelsize=8)
        for method, points in lines.items():
            data = sorted(points)
            if data:
                axis.plot(*zip(*data), 'o-', label=method, color=PALETTE.get(method), markersize=3, linewidth=1.35)
        if lines:
            axis.legend(fontsize=7, frameon=False)
    for axis in axes:
        axis.set_visible(False)
    figure.savefig(path, dpi=170)


def series(rows, key, *, method='method', transform=float):
    return {name: [(int(row['delay']), transform(row[key])) for row in values]
            for (name,), values in group(rows, method).items()}


def make_figures(output, native, synthetic, calibration):
    native_groups = group(native, 'dataset', 'pilot_snr_db')
    for field, label, transform in [('nmse', 'Mean trajectory NMSE (dB)', rms_db),
                                     ('sinr_db', 'Mean SINR (dB)', float), ('ber', 'BER (%)', percent)]:
        panels = [(f'{name} / pilot {pilot} dB', series([row for row in rows if field != 'nmse'
                   or row['method'] != 'Perfect'], field, transform=transform)) for (name, pilot), rows in native_groups.items()]
        curves(output / f'01_{field}.png', 'Published QuaDRiGa CSI / causal MRT', panels, label)
    example = [row for row in synthetic if row['pilot_snr_db'] == '15' and row['receiver'] == 'SVD']
    for field, label, transform in [('ber', 'BER (%)', percent), ('phase_deg', 'Absolute phase error (degrees)', float),
                                     ('rx_rel_phase_deg', 'Relative Rx phase error (degrees)', float),
                                     ('amp_nrmse', 'Amplitude NRMSE', float), ('iui', 'Residual IUI (dB)', rms_db)]:
        panels = [(f'{scenario} / {speed} km/h', series([row for row in rows if field != 'iui'
                   or row['method'] != 'Perfect'], field, transform=transform))
                  for (scenario, speed), rows in group(example, 'scenario', 'speed_kmh').items()]
        curves(output / f'02_{field}.png', 'Synthetic geometry / pilot 15 dB / predicted SVD', panels, label)
    pilots = [row for row in synthetic if row['receiver'] == 'SVD' and row['method'] in {'AR4', 'WiFo'}]
    for (scenario, speed), rows in group(pilots, 'scenario', 'speed_kmh').items():
        panels = [(f'{pilot} dB pilot', series(values, 'ber', transform=percent))
                  for (pilot,), values in group(rows, 'pilot_snr_db').items()]
        curves(output / f'02_noise_{scenario}_{speed}.png', f'{scenario} / {speed} km/h / Synthetic geometry', panels, 'BER (%)')
    receiver = [row for row in synthetic if row['method'] == 'WiFo' and row['pilot_snr_db'] == '15']
    panels = [(f'{scenario} / {speed} km/h', series(rows, 'priority_ber', method='receiver', transform=percent))
              for (scenario, speed), rows in group(receiver, 'scenario', 'speed_kmh').items()]
    curves(output / '02_receiver.png', 'Synthetic geometry / fixed 25% priority tones / WiFo', panels, 'Priority BER (%)')
    if calibration:
        panels = []
        for (dataset, pilot), rows in group(calibration, 'dataset', 'pilot_snr_db').items():
            panels.append((f'{dataset} / pilot {pilot} dB', {
                'Point': [(int(row['delay']), percent(row['point_ber'])) for row in rows],
                'Conservative': [(int(row['delay']), percent(row['safe_ber'])) for row in rows]}))
        curves(output / '03_priority_ber.png', 'High-priority BER on untouched trajectories', panels, 'Priority BER (%)')


def generate_report(output):
    config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
    native = read_rows(output / '01_miso.csv')
    paired = read_rows(output / '01_miso_paired.csv')
    synthetic = read_rows(output / '02_mimo.csv')
    calibration_file = output / '03_calibration.csv'
    calibration = read_rows(calibration_file) if calibration_file.exists() else []
    make_figures(output, native, synthetic, calibration)

    qualifying = [row for row in paired if all_better(row)]
    text = ['# WiFo-Semantic 晨间诊断报告｜2026-12-03', '',
            '## 决策', '',
            f'1. **WiFo 对 AR(4)：**官方 MISO 的 {len(paired)} 个子集×导频 SNR×预测跨度组合中，'
            f'{len(qualifying)} 个同时满足 NMSE 更小、有效 SINR 更高、BER 更低（各项逐条件配对 95% 区间不跨零；不作多重比较校正）。'
            '表 1 列出具体边界。官方结果不能直接外推到相干多接收阵列。',
            '2. **SoM-MIMO 信道选择：**把官方 QuaDRiGa MISO 做成原生域锚点；主 MIMO 实验用已明确轴顺序、'
            '标记合成来源的相干双端阵列，保留预测 SVD 和带额外接收导频的 LMMSE 两条基线。'
            '未获得相干多 Rx 数据前，不把官方 MISO 当成多流 MIMO；不把带导频 LMMSE 当成同开销收益。',
            '3. **接 Cityscapes 前：**固定模型到链路的轴约定和尺度，保持独立开发/校准/测试轨迹；'
            '核对导频/反馈/任务负载预算，保留 AR(4) 和无链路视觉基线；先用固定量化与固定优先级控制组做基带集成。'
            '风险校准只有在独立测试上有 BER 收益时才作为方法增益写入。', '',
            '## 1. 官方 QuaDRiGa MISO：MRT＋QPSK', '',
            f'本地 `X_val` 作为发布参考 CSI，每个子集读取 {config["official_samples"]} 条，按轨迹 30/30/40 划分开发、校准、测试。'
            '先使用发布尺度和 `[B,T,Tx,F]` 输入 WiFo，给历史注入哈希种子固定的复 AWGN；'
            '参考帧不另外加噪。原作者代码会给标签也注入噪声，因此另报告模拟带噪标签 NMSE，不能把本报告当原论文成绩复现。'
            '文件未提供每条轨迹的速度标签，边界只到子集速度范围与配置。导频 10/15/20 dB，数据名义 SNR 15 dB。', '',
            '| 子集 | 载频 / 速度 | 导频 dB | 三项稳定胜出的 Δ（快照） | WiFo−AR 平均 BER（百分点） |',
            '|---|---|---:|---|---:|']
    for (dataset, pilot), rows in group(paired, 'dataset', 'pilot_snr_db').items():
        lead = ', '.join(row['delay'] for row in rows if all_better(row)) or '无'
        profile = config['datasets'][dataset]
        text.append(f'| {dataset} | {profile["carrier_hz"]/1e9:g} GHz / {profile["speed"]} km/h | {pilot} | {lead} | '
                    f'{np.mean([percent(row["d_ber"]) for row in rows]):+.2f} |')

    text += ['', '同一强度下给出最短预测的一组绝对指标（数据 SNR 15 dB，历史导频 15 dB）：', '',
             '| 子集 | 方法 | NMSE dB | SINR dB | BER |', '|---|---|---:|---:|---:|']
    for row in native:
        if row['delay'] == '1' and row['pilot_snr_db'] == '15':
            nmse = '−∞' if row['method'] == 'Perfect' else f'{rms_db(row["nmse"]):.2f}'
            text.append(f'| {row["dataset"]} | {row["method"]} | {nmse} | {float(row["sinr_db"]):.2f} | {percent(row["ber"]):.2f}% |')

    text += ['', '## 2. 合成 MIMO：对齐、相位与噪声', '',
             'D1 网格为 90 kHz / 1 ms / 12+12 帧；D5 网格为 180 kHz / 0.5 ms / 12+12 帧。'
             '两者统一预训练输入的轴与发布单位功率尺度，并保留双端共同相位；这不是复刻 QuaDRiGa 的散射统计。'
             '阶段 1 的原网格上分别保留旧轴和 I/Q RMS、只修轴、以及修轴并用原生尺度。'
             '非平稳对照是相位连续的 30→150 km/h 速度转场压力测试，不是实测车辆轨迹。', '',
             '| 场景 / 速度 | 导频 dB | AR BER | 旧 WiFo BER | 仅修轴 BER | WiFo BER | WiFo 幅度 NRMSE / 绝对 / 跨 Rx 相位 |',
             '|---|---:|---:|---:|---:|---:|---|']
    selected = [row for row in synthetic if row['delay'] == '1' and row['receiver'] == 'SVD']
    for (scenario, speed, pilot), rows in group(selected, 'scenario', 'speed_kmh', 'pilot_snr_db').items():
        methods = {row['method']: row for row in rows}
        wifo = methods['WiFo']
        bers = [f'{percent(methods[name]["ber"]):.2f}%' if name in methods else '—'
                for name in ('AR4','WiFo_legacy','WiFo_axis_only','WiFo')]
        text.append(f'| {scenario} / {speed} | {pilot} | ' + ' | '.join(bers) +
                    f' | {float(wifo["amp_nrmse"]):.3f} / {float(wifo["phase_deg"]):.1f}° / {float(wifo["rx_rel_phase_deg"]):.1f}° |')

    text += ['', '| 场景 / 速度（15 dB 导频，Δ=1） | 预测 SVD BER | Rx-LMMSE BER | 仅排序高优先级 BER | 同一 LMMSE 全部载波 BER |',
             '|---|---:|---:|---:|---:|']
    sample = [row for row in synthetic if row['pilot_snr_db'] == '15' and row['delay'] == '1' and row['method'] == 'WiFo']
    for (scenario, speed), rows in group(sample, 'scenario', 'speed_kmh').items():
        modes = {row['receiver']: row for row in rows}
        text.append(f'| {scenario} / {speed} | {percent(modes["SVD"]["ber"]):.2f}% | '
                    f'{percent(modes["RX-LMMSE"]["ber"]):.2f}% | {percent(modes["rank-only"]["priority_ber"]):.2f}% | '
                    f'{percent(modes["rank-only"]["ber"]):.2f}% |')
    text += ['', '预测 SVD 不观察未来帧；LMMSE 用数据时刻的附加带噪接收估计（4 个正交发射维度的导频等价模型）；'
             '仅排序分支发射用固定基，预测只选择前 25% 频点，接收也需要该估计。IUI 在各自合并器之后测量，'
             '不同合并器缩放不同，跨接收机制比较优先看 BER/SINR。平均 SINR 使用每个流的 dB 平均，'
             '与阶段 1 的中位数口径不同。', '']
    changes = []
    noise_groups = group([row for row in synthetic if row['receiver'] == 'SVD' and row['method'] in {'WiFo', 'AR4'}],
                         'scenario', 'speed_kmh', 'delay')
    for labels, rows in noise_groups.items():
        by_pilot = {(row['pilot_snr_db'], row['method']): percent(row['ber']) for row in rows}
        diff = [by_pilot[(str(pilot), 'WiFo')] - by_pilot[(str(pilot), 'AR4')] for pilot in (10, 15, 20)]
        if min(diff) < 0 < max(diff):
            changes.append(f'{labels[0]}/{labels[1]} km/h/Δ={labels[2]}: ' + '/'.join(f'{value:+.2f}' for value in diff))
    text += [f'合成噪声扫描：{len(changes)}/{len(noise_groups)} 个场景×速度×Δ出现 BER 排名随导频 SNR 反转'
             '（10/15/20 dB 的观察性比较，未作显著性检验）。' + (' 示例：' + '；'.join(changes[:6]) + ' 个百分点。' if changes else ''),
             '', '## 3. 条件式风险校准', '']
    if calibration:
        benefits = sum(float(row['hi']) < 0 for row in calibration)
        harms = sum(float(row['lo']) > 0 for row in calibration)
        text += [f'{len(calibration)} 个条件由开发集在三项上占优筛出。独立校准轨迹按子载波拟合乐观偏差的单边 90% 分位数，'
                 '在不改变发射波束、功率和高优先级频点数量（25%）的情况下，只替换排序。'
                 f'测试集上 {benefits} 个条件的 BER 降幅区间不跨零，{harms} 个显著更差，其余不确定。'
                 '分位数的全频点覆盖并不保证排序后的覆盖，也不保证任务收益。', '',
                 '| 子集 | 导频 dB | 条件数 | 平均点预测 BER | 平均保守 BER | 全频点 / 选后覆盖率 |',
                 '|---|---:|---:|---:|---:|---:|']
        for (dataset, pilot), rows in group(calibration, 'dataset', 'pilot_snr_db').items():
            values = {key: np.mean([percent(row[key]) for row in rows]) for key in ('point_ber', 'safe_ber', 'all_coverage', 'selected_coverage')}
            text.append(f'| {dataset} | {pilot} | {len(rows)} | {values["point_ber"]:.2f}% | {values["safe_ber"]:.2f}% | '
                        f'{values["all_coverage"]:.1f}% / {values["selected_coverage"]:.1f}% |')
    else:
        text.append('开发集没有符合三项占优的条件，按预先定义的门槛未估计风险余量；不另用测试集选场景。')
    seconds = config['seconds']
    text += ['', '## 4. 数值、图表与运行记录', '',
             f'阶段用时：官方 MISO {seconds["native"]:.1f} s，合成 MIMO {seconds["synthetic"]:.1f} s，'
             f'校准 {seconds["calibration"]:.1f} s（不含绘图）。PyTorch 峰值预留显存 {config["memory_reserved_MiB"]} MiB。'
             '不为满足预计夜间时长而增加无预注册重复。', '',
             '- [配置与版本](config.json) · [官方 MISO 全表](01_miso.csv) · [配对区间](01_miso_paired.csv) · [合成 MIMO 全表](02_mimo.csv)',
             '- 官方曲线：[NMSE](01_nmse.png)、[SINR](01_sinr_db.png)、[BER](01_ber.png)',
             '- 合成曲线：[BER](02_ber.png)、[幅度](02_amp_nrmse.png)、[绝对相位](02_phase_deg.png)、'
             '[跨 Rx 相位](02_rx_rel_phase_deg.png)、[IUI](02_iui.png)、[接收器对照](02_receiver.png)',
             '- 合成导频噪声：' + '、'.join(f'[{path.stem}]({path.name})' for path in sorted(output.glob('02_noise_*.png')))]
    if calibration:
        text.append('- 校准：[优先级 BER](03_priority_ber.png) · [校准测试](03_calibration.csv) · [逐频点分位数](03_tone_quantiles.csv)')
    (output / 'overnight_report.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
