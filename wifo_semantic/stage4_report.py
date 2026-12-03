"""Create the paper tables and vector/raster figures from verified measurements."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .overnight import write_csv
from .stage3_step1 import condition_key, read_csv, read_json
from .stage4 import DATASETS, DELAY, METHODS, PILOTS, RANDOM_METHODS, WIDTHS, aggregate_case, check_budget, job_plan, link_budget, metrics_key


LABELS = dict(Stale='Stale CSI', AR4='AR(4)', WiFo='WiFo sequential', Random='WiFo + random', FPN='WiFo + FPN', Perfect='Perfect CSI')
STYLE = dict(Stale=('#ae4518', ':', 'x'), AR4=('#32699b', '--', '^'), WiFo=('#655583', '-.', 's'),
             Random=('#997321', '--', 'v'), FPN=('#087c63', '-', 'D'), Perfect=('#3b424a', ':', 'o'))
CONDITIONS = tuple(product(DATASETS, PILOTS))
TIMES = ('wifo_ms', 'encode_ms', 'isolated_mapping_ms', 'link_ms', 'decode_ms', 'critical_path_compute_ms')


def collect_rates(raw, root):
    base = {condition_key(row): row for row in read_csv(root/'stage2/02_fixed_link_cityscapes.csv')}
    fpn = {condition_key(row): row for row in read_csv(root/'stage3/evaluations.csv') if row['phase']=='mapping'}
    random = {condition_key(row): row for row in read_csv(root/'stage3-step2/random_seed_evaluations.csv')}
    summary = []
    for width in WIDTHS:
        if width != 48:
            source = read_csv(raw/f'C{width}/evaluations.csv')
            jobs = {metrics_key(row): row for row in source}
            if jobs.keys() != set(job_plan()) or len(source) != len(jobs):
                raise ValueError(f'incomplete C{width} evaluations')
        for dataset, pilot in CONDITIONS:
            for method in METHODS:
                if width == 48:
                    key = (dataset, pilot, DELAY)
                    rows = ([random[(*key, tag)] for tag in RANDOM_METHODS] if method=='Random'
                            else [fpn[(*key, 'sensitivity')]] if method=='FPN' else [base[(*key, method)]])
                    origin = 'previous full Cityscapes evaluation'
                else:
                    rows = [jobs[(dataset, PILOTS[0] if method=='Perfect' else pilot, name)]
                            for name in (RANDOM_METHODS if method=='Random' else (method,))]
                    origin = 'stage4' if method!='Perfect' or pilot==PILOTS[0] else 'stage4 pilot-invariant oracle reuse'
                for row in rows:
                    check_budget(row, width, dataset)
                summary.append(dict(width=width, dataset=dataset, pilot_snr_db=pilot, delay=DELAY, method=method,
                                    images=500, source=origin, **link_budget(width,dataset), **aggregate_case(rows)))
    return summary


def summarize_timing(raw):
    samples = read_csv(raw/'timing_samples.csv')
    protocol = read_json(raw/'timing_config.json')
    result = []
    for width, dataset in product(WIDTHS, DATASETS):
        group = [row for row in samples if int(row['width'])==width and row['dataset']==dataset]
        if len(group)!=protocol['repetitions'] or len({row['image_position'] for row in group})!=len(group):
            raise ValueError('missing or duplicated benchmark samples')
        for field in TIMES:
            values = [float(row[field]) for row in group]
            if not np.isfinite(values).all() or min(values)<=0:
                raise ValueError('invalid timing measurement')
            median, p95 = np.percentile(values, [50,95])
            result.append(dict(width=width, dataset=dataset, stage=field.removesuffix('_ms'),
                               samples=len(values), median_ms=float(median), p95_ms=float(p95)))
    return result


def export(figure, output, name):
    figure.savefig(output/f'{name}.pdf')
    figure.savefig(output/f'{name}.png', dpi=300)


def rate_figure(output, table):
    figure = Figure(figsize=(7.3, 5.3), layout='constrained')
    FigureCanvasAgg(figure)
    panels = figure.subplots(2, 2, sharex=True, sharey=True)
    for number, (axis, (dataset,pilot)) in enumerate(zip(panels.flat, CONDITIONS, strict=True)):
        for method in METHODS:
            color, line, marker = STYLE[method]
            points = [table[(width,dataset,pilot,method)] for width in WIDTHS]
            kwargs = dict(color=color, linestyle=line, marker=marker, markersize=4, linewidth=1.35, label=LABELS[method])
            xvals = [row['payload_bits_per_image']/1e6 for row in points]
            scores = [row['ap'] for row in points]
            if method == 'Random':
                axis.errorbar(xvals,scores,yerr=[row['ap_seed_sd'] for row in points],capsize=2,**kwargs)
            else:
                axis.plot(xvals,scores,**kwargs)
        axis.set_title(f'({chr(97+number)}) {dataset}, pilot SNR {pilot} dB', loc='left', fontsize=10)
        axis.set_xticks([link_budget(width,dataset)['payload_bits_per_image']/1e6 for width in WIDTHS], ['C12\n0.393','C24\n0.786','C48\n1.573'])
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y', alpha=.23)
        axis.tick_params(labelsize=8)
    panels[0,0].set_ylabel('Mask AP')
    panels[1,0].set_ylabel('Mask AP')
    figure.supxlabel('Payload (Mbit/image); prediction horizon Δ=6', fontsize=10)
    handles, labels = panels[0,0].get_legend_handles_labels()
    order = [labels.index(LABELS[method]) for method in METHODS]
    figure.legend([handles[index] for index in order], [labels[index] for index in order], loc='outside upper center',
                  ncols=3, frameon=False, fontsize=8)
    export(figure,output,'fig_rate_accuracy')


def physics_figure(output, root):
    rows = read_csv(root/'stage1-overnight/01_miso.csv')
    figure = Figure(figsize=(7.3, 4.5), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex='col', sharey='row')
    for column, dataset in enumerate(DATASETS):
        for row_index, (field, label) in enumerate((('nmse','NMSE (dB)'),('ber','Uncoded BER (%)'))):
            axis = axes[row_index,column]
            for method in ('Stale','AR4','WiFo','Perfect'):
                if field=='nmse' and method=='Perfect':
                    continue
                group = sorted((row for row in rows if row['dataset']==dataset and row['pilot_snr_db']=='10' and row['method']==method),
                               key=lambda row: int(row['delay']))
                values = [float(row[field]) for row in group]
                color,line,marker = STYLE[method]
                axis.plot([float(row['delay_ms']) for row in group],10*np.log10(values) if field=='nmse' else np.asarray(values)*100,
                          color=color, linestyle=line, marker=marker, linewidth=1.35, markersize=3, label='WiFo' if method=='WiFo' else LABELS[method])
            axis.spines[['top','right']].set_visible(False)
            axis.grid(axis='y',alpha=.23)
            axis.tick_params(labelsize=8)
            if column==0:
                axis.set_ylabel(label)
            if row_index==0:
                axis.set_title(f'{dataset} | historical pilot SNR 10 dB', fontsize=10)
            else:
                axis.set_xlabel('Prediction horizon (ms)')
    handles,labels = axes[1,0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside upper center',ncols=4,frameon=False,fontsize=8)
    export(figure,output,'fig_native_link')


def effects_figure(output, table):
    figure = Figure(figsize=(7.3, 3.1), layout='constrained')
    FigureCanvasAgg(figure)
    panels = figure.subplots(1,3,sharey=True)
    xvals = np.arange(len(CONDITIONS))
    for axis,width in zip(panels,WIDTHS,strict=True):
        for test,ref,label,color in (('Random','WiFo','Random − sequential','#997321'),('FPN','Random','FPN − random','#087c63')):
            delta = [table[(width,*key,test)]['ap']-table[(width,*key,ref)]['ap'] for key in CONDITIONS]
            axis.plot(xvals,delta,'o-',label=label,color=color,markersize=4)
        axis.axhline(0,color='#777777',lw=.8,ls='--')
        axis.set_xticks(xvals,[f'{dataset}\n{pilot} dB' for dataset,pilot in CONDITIONS],fontsize=8)
        axis.set_title(f'C{width}',fontsize=10)
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',alpha=.23)
    panels[0].set_ylabel('Mask AP difference (points)')
    handles,labels = panels[0].get_legend_handles_labels()
    figure.legend(handles,labels,loc='outside upper center',ncols=2,frameon=False,fontsize=8)
    export(figure,output,'fig_mapping_effects')


def generate(raw, root, output):
    rows = collect_rates(raw,root)
    timings = summarize_timing(raw)
    protocol = read_json(raw/'timing_config.json')
    params = {int(row['width']): row for row in read_csv(raw/'parameters.csv')}
    calibration = {int(row['width']): row for row in read_csv(raw/'calibration_cost.csv')}
    table = {(row['width'],row['dataset'],row['pilot_snr_db'],row['method']): row for row in rows}
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'compression_results.csv',rows)
    write_csv(output/'timing_summary.csv',timings)
    costs = [{**params[width],**calibration[width]} for width in WIDTHS]
    write_csv(output/'parameter_and_calibration_cost.csv',costs)
    rate_figure(output,table)
    physics_figure(output,root)
    effects_figure(output,table)
    no_link = read_json(root/'stage2/01_no_link_cityscapes.json')
    control = read_json(root/'stage2/02_quantized_no_error.json')
    notes = ['# WiFo-Semantic：论文表格与图件汇总','',
             '**主方案：冻结 WiFo Base + 零训练 FPN 重构敏感度优先映射。** 末轮只做推理；不把 CA-MCE/CA-MCD 微调作为主方法。','',
             '## 表 1：实验设置与信息边界','',
             '| 项目 | 设定 |','|---|---|',
             '| 视觉数据 | Cityscapes 官方 500 张验证图；三档各自使用对应官方 SoM-MIMO checkpoint |',
             '| 原生信道 | WiFo 的 QuaDRiGa D5（4 Tx、64 频点）和 D17（32 Tx、32 频点），均为单 Rx、单流 MRT |',
             '| 时间与噪声 | Δ=6（3 ms），历史导频估计 SNR 10/15 dB，数据名义 SNR 15 dB |',
             '| 配对 | 沿用相同 500 个图像–轨迹绑定、按图像/频点确定数据噪声、固定功率，所有方法共享条件 |',
             '| 量化与映射 | 固定 4-bit/QPSK；按预测 SNR 做稳定排序；FPN 排名用相同 12 张 train 图对各 checkpoint 单独标定 |',
             '| 参照与统计 | Perfect 使用未来真值，同一信道/跨度下不依赖历史导频 SNR；随机为 71/83/109 三个完整 AP 的均值（非合并框） |','',
             f'无链路 R50-FPN AP/AP50 **{no_link["ap"]:.2f}/{no_link["ap50"]:.2f}**；C48 无误码量化参考 **{control["ap"]:.2f}/{control["ap50"]:.2f}**。两者的模型不同，前者不是 C48 的理论上界。','',
             '## 表 2：AP 与压缩率','',
             '每格为 **Mask AP / AP50**；随机 AP 样本标准差单列在 CSV 和图 1 中。C48 沿用阶段二与三的正式结果；C12/C24 是新增。','',
             '| 档位 | 信道 / 导频 | Stale | AR(4) | WiFo 顺序 | WiFo 随机 | WiFo FPN | Perfect CSI |','|---|---|---:|---:|---:|---:|---:|---:|']
    for width in WIDTHS:
        for dataset,pilot in CONDITIONS:
            values = [table[(width,dataset,pilot,method)] for method in METHODS]
            notes.append(f'| C{width} | {dataset} / {pilot} dB | '+' | '.join(f'{row["ap"]:.2f} / {row["ap50"]:.2f}' for row in values)+' |')
    notes += ['', '| 档位 | 顺序 AP | 随机 AP | FPN AP | Perfect AP | 随机 − 顺序 | FPN − 随机 | FPN − 顺序 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for width in WIDTHS:
        values = {method: mean(table[(width,*key,method)]['ap'] for key in CONDITIONS) for method in METHODS}
        notes.append(f'| C{width} | {values["WiFo"]:.2f} | {values["Random"]:.2f} | {values["FPN"]:.2f} | {values["Perfect"]:.2f} | '
                     f'{values["Random"]-values["WiFo"]:+.2f} | {values["FPN"]-values["Random"]:+.2f} | {values["FPN"]-values["WiFo"]:+.2f} |')
    deltas = [table[(width,*key,'FPN')]['ap']-table[(width,*key,'WiFo')]['ap'] for width,key in product(WIDTHS,CONDITIONS)]
    semantic = [table[(width,*key,'FPN')]['ap']-table[(width,*key,'Random')]['ap'] for width,key in product(WIDTHS,CONDITIONS)]
    half_rate = [table[(24,*key,'FPN')]['ap']-table[(48,*key,'WiFo')]['ap'] for key in CONDITIONS]
    notes += ['',f'FPN 相对顺序在 **{sum(delta>0 for delta in deltas)}/12** 个档位×条件提高 AP，平均 **{mean(deltas):+.2f} 点**；'
                 f'相对随机在 **{sum(delta>0 for delta in semantic)}/12** 提高，平均 **{mean(semantic):+.2f} 点**。不同档位分别使用对应的权重和重新标定的排名，'
                 '这检验映射规则可跨压缩率复用，不代表同一套通道索引或同一视觉 checkpoint 无需调整。', '',
              f'C24 + FPN 的 payload 为 C48 的一半，在 {sum(delta>0 for delta in half_rate)}/4 个匹配条件下超过 C48 顺序映射，'
              f'平均差 {mean(half_rate):+.2f} 点。这是两种不同官方 checkpoint 的端到端负载–精度取舍，不是固定编码器的码率扫参。', '',
              '[全表、预算、BER 与特征 MSE](compression_results.csv) · [图 1 PDF](fig_rate_accuracy.pdf) · [图 1 PNG](fig_rate_accuracy.png) · [图 3 PDF](fig_mapping_effects.pdf) · [图 3 PNG](fig_mapping_effects.png)','',
              '## 表 3：传输负载与信令','',
              '| 档位 | payload bit/图 | QPSK 数据 RE/图 | D5 OFDM 符号 | D17 OFDM 符号 | 量化元数据 bit/图 | 新增映射 bit/图 |','|---|---:|---:|---:|---:|---:|---:|']
    for width in WIDTHS:
        first,second = (link_budget(width,dataset) for dataset in DATASETS)
        notes.append(f'| C{width} | {first["payload_bits_per_image"]:,} | {first["data_re_per_image"]:,} | {first["ofdm_symbols_per_image"]:,} | {second["ofdm_symbols_per_image"]:,} | 128 | 0 |')
    notes += ['', '每图保持 D5/D17 的历史导频预算 3,072/8,192 RE；payload 不包含另计 128 bit 量化元数据。排序由两端共享的预测 CSI 和预置通道排名确定，'
              '没有新增索引、反馈字段或导频；**0 是边际开销，不是系统总信令为 0**。共享 CSI 的取得成本未实现，排名的一次性配置分发不计入每图。','',
              '## 表 4：参数、离线标定与在线计算','',
              '| 档位 | WiFo 参数 | SoM-MIMO 编码参数 | SoM-MIMO 解码/检测参数 | SoM-MIMO 总参数 | 新增参数 | 12 图离线标定（秒；ms/图） |','|---|---:|---:|---:|---:|---:|---:|']
    for row in costs:
        notes.append(f'| C{row["width"]} | {int(row["wifo_parameters"]):,} | {int(row["tx_parameters"]):,} | '
                     f'{int(row["rx_parameters"]):,} | {int(row["som_parameters"]):,} | 0 | {float(row["total_seconds"]):.2f}；{float(row["ms_per_calibration_image"]):.1f} |')
    notes += ['',f'在线计时：{protocol["device"]}，FP32、关闭 TF32、batch=1，1024×2048；各档位/信道先预热 {protocol["warmup"]} 张，'
              f'再计 {protocol["repetitions"]} 张。每段同步 GPU，含必要的主机–设备传输；不含读图、检查点加载、评分、仿真噪声生成及无线时延。'
              'WiFo 每次计一张图所配的单接收端 CSI 窗口。离线标定复用冻结视觉模型，包含 12 图上的逐通道扰动解码；'
              '不计入在线时延（C48 的标定耗时来自阶段 3.1，当时的系统负载未对齐）。下表为中位数（P95 见 CSV）。','',
              '| 档位 / 信道 | WiFo | TX 编码 | 重排与逆重排¹ | 数字基带 | RX 解码与检测 | 串行计算² |','|---|---:|---:|---:|---:|---:|---:|']
    timing_table = {(row['width'],row['dataset'],row['stage']): row for row in timings}
    for width,dataset in product(WIDTHS,DATASETS):
        values = [timing_table[(width,dataset,field.removesuffix('_ms'))]['median_ms'] for field in TIMES]
        notes.append(f'| C{width} / {dataset} | '+' | '.join(f'{value:.2f}' for value in values)+' |')
    notes += ['', '单位：ms/图。¹ 独立测量 CPU 打包、排序和逆映射；该环节已经包含在数字基带中，不再加一次。² 对每图先求 WiFo+TX+数字基带+RX 的和，再统计中位数。'
              '这是本机串行纯计算口径，不是 OTA 时延、并发吞吐或实时性保证。WiFo、编解码及映射/校准在共享 CSI 假设下均不额外增加每图信令。','',
              '[延迟中位数/P95](timing_summary.csv) · [原始计时样本](timing_samples.csv) · [计时设置](timing_config.json) · [参数与标定开销](parameter_and_calibration_cost.csv)','',
              '## 表 5：机制证据与保留的负结果','',
              '| 实验 | 可报告结果 | 边界 |','|---|---|---|',
              '| 原生 MISO 预测 | D1/D5/D17，70/96 条件的 NMSE/SINR/BER 同向占优；D17 预测 3–8 帧在三档导频 SNR 均通过逐条件判据 | 配对区间未做多重比较校正 |',
              '| 早期合成 MIMO | 修正 WiFo 输入轴可改善，但不是高速多流的充分条件；带附加接收导频的 LMMSE 降低 BER | 后者不是同信令预算；不能用原生 MISO 结果替代 |',
              '| C48 端到端 CSI | 相对 AR(4)，原配对 8/8 条件 AP/AP50 提升，平均 AP +1.46；两组新绑定 4/4 复现，+0.71 至 +3.23 | 新绑定共用轨迹池；不是新轨迹分布上的复现 |',
              '| C48 映射消融 | Δ=4/6 的 8 条件，随机相对顺序 +1.11 AP 点，FPN 相对随机 +0.49 AP 点 | 不是全部收益都来自语义排序；仅三个随机种子 |',
              '| MSE 微调消融 | 8/8 条件 MSE 降低，平均 AP −0.12 点 | 不纳入主方案；单次微调，不能否定其他任务导向目标 |','',
              '[图 2 PDF](fig_native_link.pdf) · [图 2 PNG](fig_native_link.png) · [原生与合成诊断](../stage1-overnight/overnight_report.md) · [C48 评估](../stage2/stage2_report.md) · '
              '[跨配对复现](../stage3/stage3_step1_report.md) · [随机与微调消融](../stage3-step2/stage3_step2_report.md)','',
              '[C12 逐种子实测](C12/evaluations.csv) · [C24 逐种子实测](C24/evaluations.csv) · [C12 标定清单](C12/calibration.json) · [C24 标定清单](C24/calibration.json)', '',
              '## 可直接使用的图注与限制','',
              '- **图 1**：D5/D17 在 Δ=6 和两种导频 SNR 下，比较六种方法的负载–Mask AP。横坐标为固定量化 payload，随机误差棒为三种子样本标准差；不是 AP 置信区间。',
              '- **图 2**：原生 QuaDRiGa MISO 在导频 10 dB 下的预测误差和解调 BER；各数据集采用真实快照间隔将跨度换为 ms。该图显示通信链路结果，不代表多流 MIMO。',
              '- **图 3**：每档位上随机－顺序与 FPN－随机的配对差。第一项包含整套重排效应，既不单独识别交织，也不能代替语义排序的直接对照。',
              '- 所有阶段四结果复用固定图像–轨迹配对，对每图整个 payload 回放同一个未来 CSI 快照；不宣称完整包内时变、实时空口或独立跨域统计显著性。','',
              '论文来源：[WiFo](https://arxiv.org/abs/2412.08908) · [SoM-MIMO](https://arxiv.org/abs/2509.02031)；实验脚本和本地复现入口见仓库 README。']
    (output/'paper_tables_and_figures.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path('runs/stage4'))
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--output',type=Path,default=Path('results/paper_summary'))
    args = parser.parse_args()
    generate(args.raw,args.results,args.output)
