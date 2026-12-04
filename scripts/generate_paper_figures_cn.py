"""Build Chinese publication figures from pinned CSVs and local Cityscapes inference."""

import argparse
import csv
from io import StringIO
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fonts, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as DrawPath
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = '17fc44e630c9952fc35d092581cee9a33aa27968'
RESULT2 = 'results/stage2/02_fixed_link_cityscapes.csv'
RESULT3 = 'results/stage3-step2/random_control_comparison.csv'
ADAPTER = 'results/stage3-step2/adapter_evaluations.csv'
RATE = 'results/paper_summary/compression_results.csv'
CONDITIONS = tuple((pilot, delay) for pilot in (10, 15) for delay in (4, 6))
DOMAINS = ('D5', 'D17')
WIDTHS = (12, 24, 48)
COLORS = dict(fpn='#c43c35', wifo='#1f77b4', ar='#6baed6', random='#d95f02', stale='#64748b',
              gray='#94a3b8', ink='#1e293b', grid='#cbd5e1', tint='#f8f9fb')
VISUAL_METHODS = ('Stale', 'AR4', 'WiFo', 'FPN')
VISUAL_LABELS = ('过时 CSI', 'AR(4)', 'WiFo 顺序', 'WiFo + FPN')
NAMES = ('fig2_c48_d5_d17_mask_ap', 'fig3_ablation_decomposition_mse_ap',
         'fig4_compression_payload_tradeoff', 'fig5_cityscapes_visual_comparison')
SCORE_CUTOFF = .35
SHORTLIST_COUNT = 20
VEHICLES = ('car', 'truck', 'bus')


def git_bytes(relative):
    return subprocess.check_output(['git', 'show', f'{REVISION}:{relative}'], cwd=ROOT)


def pinned_csv(relative):
    return list(csv.DictReader(StringIO(git_bytes(relative).decode('utf-8-sig'))))


def index(rows, fields):
    indexed = {tuple(row[field] for field in fields): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'duplicate measurements for keys {fields}')
    return indexed


def numeric_data():
    keys = ('dataset', 'pilot_snr_db', 'delay', 'method')
    base = index(pinned_csv(RESULT2), keys)
    ablation = index(pinned_csv(RESULT3), keys)
    adapter = pinned_csv(ADAPTER)
    adapter_index = index(adapter, keys)
    widths = index(pinned_csv(RATE), ('width', *keys))
    two, four = {}, {}
    grouped = {method: [] for method in ('sequence', 'random', 'sensitivity', 'variance', 'bf16')}
    for domain in DOMAINS:
        for pilot, delay in CONDITIONS:
            prefix = (domain, str(pilot), str(delay))
            for method in ('Stale', 'AR4', 'WiFo', 'Perfect', 'FPN'):
                row = ablation[(*prefix, 'sensitivity')] if method == 'FPN' else base[(*prefix, method)]
                two[(domain, pilot, delay, method)] = float(row['ap'])
            for method in grouped:
                row = adapter_index[(*prefix, 'CA-MCE/CA-MCD')] if method == 'bf16' else ablation[(*prefix, method)]
                grouped[method].append(row)
    averages = {method: {field: mean(float(row[field]) for row in rows) for field in ('ap', 'feature_mse')}
                for method, rows in grouped.items()}
    wins = tuple(sum(float(left['ap']) > float(right['ap']) for left, right in zip(grouped[candidate], grouped['sequence' if candidate == 'random' else 'random'], strict=True))
                 for candidate in ('random', 'sensitivity'))
    for width in WIDTHS:
        for method in ('AR4', 'WiFo', 'Random', 'FPN'):
            rows = [widths[(str(width), domain, str(pilot), '6', method)] for domain in DOMAINS for pilot in (10, 15)]
            payloads = {int(row['payload_bits_per_image']) for row in rows}
            if len(payloads) != 1 or {int(row['images']) for row in rows} != {500}:
                raise ValueError('inconsistent compression sweep')
            four[(width, method)] = (payloads.pop(), mean(float(row['ap']) for row in rows))
    half_rate = [float(widths[('24', domain, str(pilot), '6', 'FPN')]['ap']) -
                 float(widths[('48', domain, str(pilot), '6', 'WiFo')]['ap']) for domain in DOMAINS for pilot in (10, 15)]
    return dict(two=two, perfect=mean(value for key, value in two.items() if key[-1] == 'Perfect'),
                three=[averages[method] for method in ('sequence', 'random', 'sensitivity')],
                ablation=averages, wins=wins, four=four, half_rate_wins=sum(value > 0 for value in half_rate),
                half_rate_gap=mean(half_rate))


def configure_fonts(chinese_font, latin_font):
    for name in (chinese_font, latin_font):
        if fonts.findfont(name, fallback_to_default=False) is None:
            raise ValueError(f'Install font {name!r} before rendering')
    plt.rcParams.update({'font.family': [latin_font, chinese_font], 'font.size': 9,
                         'axes.labelsize': 9.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'legend.fontsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'text.color': COLORS['ink'], 'axes.labelcolor': COLORS['ink'], 'axes.edgecolor': COLORS['ink'],
                         'xtick.color': COLORS['ink'], 'ytick.color': COLORS['ink'], 'axes.linewidth': .65,
                         'mathtext.fontset': 'stix', 'axes.unicode_minus': True, 'pdf.fonttype': 42,
                         'pdf.compression': 9, 'savefig.facecolor': 'white'})


def canvas(height_mm, **kwargs):
    return plt.subplots(figsize=(170/25.4, height_mm/25.4), **kwargs)


def grid(axis):
    axis.set_axisbelow(True)
    axis.grid(axis='y', color=COLORS['grid'], linestyle='--', alpha=.6, linewidth=.55)
    axis.tick_params(direction='out', length=3, width=.6)


def save(figure, output, name):
    figure.savefig(output/f'{name}.png', dpi=300)
    figure.savefig(output/f'{name}.pdf', metadata={'Creator': 'WiFo-Semantic figure generator', 'CreationDate': None})
    plt.close(figure)


def series(axis, xpos, ypos, method):
    styles = {'Stale': ('stale', ':', 'x', '过时 CSI'), 'AR4': ('ar', '--', 's', 'AR(4)'),
              'WiFo': ('wifo', '-.', 'D', 'WiFo 顺序'), 'Random': ('random', '-.', '^', '三种子随机'),
              'FPN': ('fpn', '-', 'o', 'WiFo + FPN')}
    color, dash, marker, label = styles[method]
    fill = 'white' if method in ('AR4', 'WiFo', 'Random') else COLORS[color]
    return axis.plot(xpos, ypos, linestyle=dash, marker=marker, color=COLORS[color], markerfacecolor=fill,
                     linewidth=1.55 if method == 'FPN' else 1.17, markersize=4.6, label=label)[0]


def legend(figure, handles, *, columns):
    frame = figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.985), ncol=columns,
                          frameon=True, columnspacing=1.25, handlelength=2.25, borderpad=.38)
    frame.get_frame().set_facecolor(COLORS['tint'])
    frame.get_frame().set_edgecolor(COLORS['grid'])
    frame.get_frame().set_linewidth(.5)


def fig2(data, output):
    figure, axes = canvas(81, nrows=1, ncols=2, sharey=True)
    figure.subplots_adjust(left=.094, right=.984, top=.755, bottom=.21, wspace=.145)
    positions = np.array([0, 1, 2.3, 3.3])
    for panel, (axis, domain) in enumerate(zip(axes, DOMAINS, strict=True)):
        handles = [series(axis, positions, [data['two'][(domain, pilot, delay, method)] for pilot, delay in CONDITIONS], method)
                   for method in VISUAL_METHODS]
        perfect = axis.axhline(data['perfect'], color=COLORS['stale'], linestyle=(0,(4,3)), linewidth=.9,
                              label=f'Perfect CSI（{data["perfect"]:.2f}）')
        axis.axvline(1.65, color=COLORS['grid'], linewidth=.7)
        axis.set_xticks(positions, ['Δ=4','Δ=6']*2)
        for center, label in ((.5, '10 dB'), (2.8, '15 dB')):
            axis.text(center, -.187, label, transform=axis.get_xaxis_transform(), ha='center', va='top')
        axis.set_xlim(-.24,3.54)
        axis.set_ylim(5,35)
        axis.set_yticks(range(5,36,5))
        axis.tick_params(axis='y', labelleft=True)
        grid(axis)
        axis.text(0,1.04, ('(a) D5：2.5 GHz，120–300 km/h' if panel==0 else '(b) D17：3.5 GHz，未见载频'),
                  transform=axis.transAxes, fontsize=9.5, va='bottom')
    axes[0].set_ylabel('掩码平均精度（Mask AP）')
    figure.supxlabel('预测跨度与导频信噪比', fontsize=9, y=.025)
    legend(figure, [*handles, perfect], columns=3)
    save(figure, output, NAMES[0])


def fig3(data, output):
    figure, axes = canvas(78, nrows=1, ncols=2, gridspec_kw={'width_ratios': [1,1.11]})
    figure.subplots_adjust(left=.092, right=.972, top=.88, bottom=.20, wspace=.33)
    axis = axes[0]
    scores = [row['ap'] for row in data['three']]
    for position, (score, color, label, hatch) in enumerate(zip(scores, ('wifo','random','fpn'),
                 ('顺序','随机','FPN'), ('','///',''), strict=True)):
        axis.bar(position,score-27.5,bottom=27.5,width=.58,facecolor=COLORS[color] if not hatch else COLORS['tint'],
                 edgecolor=COLORS[color],hatch=hatch,linewidth=.85)
        axis.text(position,score+.065,f'{score:.2f}',ha='center',va='bottom')
        if position:
            delta = score-scores[position-1]
            height = score+.48
            axis.plot([position-1, position-1, position, position], [height-.09,height,height,height-.09],
                      color=COLORS['stale'],linewidth=.65)
            axis.text(position-.5,height+.055,f'+{delta:.2f} 点 · {data["wins"][position-1]}/8',ha='center',va='bottom')
    axis.set_xticks(range(3),['顺序映射','三种子随机','FPN 映射'])
    axis.set_ylim(27.5,31.33)
    axis.set_yticks([28,29,30,31])
    axis.set_xlim(-.53,2.54)
    axis.set_ylabel('Mask AP')
    grid(axis)
    axis.text(0,1.04,'(a) 映射增益拆解',transform=axis.transAxes,fontsize=9.5)

    axis = axes[1]
    bounds = axis.get_position()
    ap_axis = axis.twinx()
    axis.set_position([bounds.x0,bounds.y0,.916-bounds.x0,bounds.height])
    ap_axis.spines[['top','right','left','bottom']].set_visible(False)
    methods = ('variance','sensitivity','bf16')
    baseline = data['ablation']['sequence']
    rows = [data['ablation'][method] for method in methods]
    mse_drop = [100*(baseline['feature_mse']-row['feature_mse'])/baseline['feature_mse'] for row in rows]
    ap_gain = [row['ap']-baseline['ap'] for row in rows]
    positions = np.arange(len(methods))
    mse_bars = axis.bar(positions-.22,mse_drop,width=.36,facecolor=COLORS['ar'],edgecolor=COLORS['wifo'],
                        hatch='///',linewidth=.65)
    ap_bars = ap_axis.bar(positions+.22,ap_gain,width=.36,color=[COLORS[key] for key in ('random','fpn','random')])
    axis.bar_label(mse_bars,labels=[f'{value:.2f}%' for value in mse_drop],padding=2,fontsize=9)
    ap_labels = ap_axis.bar_label(ap_bars,labels=[f'{value:+.2f} 点' for value in ap_gain],padding=2,fontsize=9)
    ap_labels[0].set_position((3,8))
    left, right = positions[1:]+.22
    bracket_y = max(ap_gain[1:])+.28
    ap_axis.plot([left,left,right,right],[bracket_y-.06,bracket_y,bracket_y,bracket_y-.06],
                 color=COLORS['stale'],linewidth=.65)
    ap_axis.annotate(f'{ap_gain[2]-ap_gain[1]:+.2f} 点'.replace('-', '−'),((left+right)/2,bracket_y),
                     xytext=(0,2),textcoords='offset points',ha='center',va='bottom',color=COLORS['stale'])
    axis.set(xlim=(-.56,2.62),ylim=(0,6.5),ylabel='特征 MSE 降幅（%）')
    ap_axis.set(ylim=(0,2.6),ylabel='Mask AP 增幅（点）')
    axis.set_yticks([0,2,4,6])
    ap_axis.set_yticks([0,.8,1.6,2.4],['0','0.8','1.6','2.4'])
    axis.set_xticks(positions,['方差排序','FPN 映射','BF16 微调'])
    axis.set_xlabel('相对 WiFo 顺序映射',fontsize=9)
    ap_axis.tick_params(direction='out',length=3,width=.6)
    ap_axis.yaxis.labelpad = 3
    axis.legend(handles=[Patch(facecolor=COLORS['ar'],edgecolor=COLORS['wifo'],hatch='///',label='MSE 降幅'),
                         Patch(facecolor=COLORS['random'],label='AP 增幅')],loc='upper center',ncols=2,
                frameon=True,facecolor=COLORS['tint'],edgecolor=COLORS['grid'],columnspacing=.85,handlelength=1.1,
                borderpad=.3)
    axis.text(0,1.04,'(b) 特征误差与任务精度',transform=axis.transAxes,fontsize=9.5)
    grid(axis)
    save(figure, output, NAMES[1])


def fig4(data, output):
    figure, axis = canvas(77)
    figure.subplots_adjust(left=.13, right=.96, top=.79, bottom=.23)
    rows = data['four']
    handles = [series(axis, *zip(*(rows[(width, method)] for width in WIDTHS)), method)
               for method in ('AR4','WiFo','Random','FPN')]
    reference = rows[(48,'WiFo')][1]
    axis.axhline(reference,color=COLORS['gray'],linestyle=(0,(4,3)),linewidth=.9,label='C48 顺序参照')
    axis.text(.988,reference-.26,f'C48 顺序：{reference:.2f}',transform=axis.get_yaxis_transform(),
              color=COLORS['stale'],ha='right',va='top',fontsize=9)
    position, value = rows[(24,'FPN')]
    axis.annotate(f'C24 + FPN：{value:.2f}\n半载荷，{data["half_rate_wins"]}/4 条件占优',
                  (position,value),xytext=(900000,23.87),ha='left',va='center',
                  arrowprops={'arrowstyle':'->','color':COLORS['stale'],'linewidth':.7,'connectionstyle':'arc3,rad=-.18'},
                  bbox={'boxstyle':'round,pad=.30','facecolor':COLORS['tint'],'edgecolor':COLORS['grid'],'linewidth':.6})
    axis.set_xlim(270000, 1695000)
    axis.set_ylim(21,30.25)
    axis.set_yticks([22,24,26,28,30])
    axis.ticklabel_format(axis='x', style='plain')
    axis.set_xticks([rows[(width,'FPN')][0] for width in WIDTHS],
                   [f'C{width}\n{rows[(width,"FPN")][0]:,}' for width in WIDTHS])
    axis.set_xlabel('量化有效载荷（bit/图）')
    axis.set_ylabel('Mask AP')
    grid(axis)
    legend(figure, handles, columns=4)
    save(figure, output, NAMES[2])


def instance_path(root, record):
    image = Path(record['file_name'])
    stem = image.stem.removesuffix('_leftImg8bit')
    return root/'gtFine/val'/image.parent.name/f'{stem}_gtFine_instanceIds.png'


def scene_shortlist(root, records):
    from PIL import Image

    ranked = []
    for position, record in enumerate(records):
        with Image.open(instance_path(root, record)) as source:
            pixels = np.asarray(source)
        counts = np.bincount(pixels.ravel(), minlength=29000)
        cars = int(np.count_nonzero(counts[26000:29000] >= 100))
        people = int(np.count_nonzero((counts[24000:25000] >= 100) & (counts[24000:25000] <= 2500)))
        if cars >= 8 and people >= 3:
            ranked.append((cars + 2*people, position, cars, people))
    return sorted(ranked, key=lambda row: (-row[0], row[1]))[:SHORTLIST_COUNT]


def valid_matches(truth, instances):
    from wifo_semantic.stage2_matching import match_image
    from wifo_semantic.stage2_vision import CITYSCAPES_CLASSES

    classes = [CITYSCAPES_CLASSES[int(code)] for code in instances.pred_classes]
    matches = match_image(truth,instances.pred_masks.numpy(),classes,instances.scores.tolist(),'panel')
    return {group: sum(instance['instID']>=1000 and instance['pixelCount']>=100 and
                       any(pred['intersection']/(instance['pixelCount']+pred['pixelCount']-pred['intersection'])>.5
                           for pred in instance['matchedPred']) for instance in matches['groundTruth'][group])
            for group in ('person', *VEHICLES)}


def vector_prediction(instances):
    import cv2

    outlines = []
    for box, mask, category, score in zip(instances.pred_boxes.tensor.tolist(), instances.pred_masks.numpy(),
                                           instances.pred_classes.tolist(),instances.scores.tolist(),strict=True):
        contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        polygons = [cv2.approxPolyDP(contour,.65,True)[:,0].tolist() for contour in contours if len(contour)>=3]
        outlines.append(dict(box=box, polygons=[polygon for polygon in polygons if len(polygon)>=3],category=category,score=score))
    return outlines


def get_visual_data(args):
    import torch
    from PIL import Image
    from wifo_semantic.stage2_baseband import link
    from wifo_semantic.stage2_link import channels, load_som, noise_for_image, predictions, receive_masks, source_encoding
    from wifo_semantic.stage2_matching import ground_truth
    from wifo_semantic.stage2_vision import cityscapes_records
    from wifo_semantic.stage3_mapping import PriorityMapping
    from wifo_semantic.stage3_step1 import digest
    from wifo_semantic.wifo import FrozenWiFo

    dataset = args.cityscapes.resolve()
    records = cityscapes_records(dataset)
    source = json.loads(git_bytes('results/stage2/02_link_config.json'))
    if [Path(row['file_name']).name for row in records] != source['source_images']:
        raise ValueError('Cityscapes order differs from pinned run')
    checkpoint = args.checkpoints/'SoM_MIMO_C48.pth'
    if digest(checkpoint) != source['checkpoint_sha256']:
        raise ValueError('C48 hash differs from pinned run')
    calibrate = json.loads(git_bytes('results/stage3/calibration.json'))
    mapping = PriorityMapping(calibrate['channel_order']['sensitivity'])
    shortlist = scene_shortlist(dataset, records)
    if not shortlist:
        raise ValueError('No dense vehicle / small pedestrian scenes found')
    sys.path[:0] = [str(args.detectron2.resolve()),str(args.som.resolve())]
    from detectron2.data import DatasetMapper

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(0)
    cap = min(9*2**30, free-768*2**20)
    if cap < 5*2**30:
        raise RuntimeError('at least 5.75 GiB free CUDA memory required')
    torch.cuda.set_per_process_memory_fraction(cap/total,0)
    frames, trajectory_ids = channels('D17', args.data_root, len(records))
    if trajectory_ids.tolist() != source['channel_trajectories']['D17']:
        raise ValueError('D17 image-trajectory binding differs from pinned run')
    wireless = FrozenWiFo(args.wifo_root,args.wifo_root/'WiFo/wifo_base.pkl',device='cuda:0',batch_size=16)
    csi = predictions('D17',frames,10,wireless)
    del wireless, frames
    torch.cuda.empty_cache()
    cfg, model = load_som(args.som,checkpoint)
    model = model.to('cuda:0')
    mapper = DatasetMapper(cfg,is_train=False)
    candidates = []
    with torch.inference_mode():
        for _, position, cars, people in shortlist:
            record = records[position]
            inputs = [mapper(record)]
            images,reference,std,feature = source_encoding(model,inputs)
            context = (SimpleNamespace(tensor=reference,image_sizes=images.image_sizes), reference, std,feature.shape)
            features = feature.flatten(1).cpu().numpy()
            actual = csi['Perfect'][position:position+1,5,:,0]
            noise = noise_for_image(position,features.shape[1],actual.shape[1])
            with Image.open(instance_path(dataset,record)) as labels:
                truth = ground_truth(np.asarray(labels))
            predictions_by_method = {}
            for method in VISUAL_METHODS:
                estimate = csi['WiFo' if method=='FPN' else method][position:position+1,5,:,0]
                signal = link(features,actual,estimate,noise,mapping=mapping if method=='FPN' else None)
                masks = receive_masks(model,inputs,context,signal.received)[0]['instances']
                kept = masks[masks.scores>=SCORE_CUTOFF].to('cpu')
                predictions_by_method[method] = dict(detail=vector_prediction(kept),matched=valid_matches(truth,kept))
            good = predictions_by_method['FPN']['matched']
            ordinary = predictions_by_method['WiFo']['matched']
            aged = predictions_by_method['Stale']['matched']
            difference = lambda left, right: sum(left.values()) + left['person'] - sum(right.values()) - right['person']
            ranking = (difference(good,ordinary), difference(good,aged), -position)
            print(f"Visual selection: {Path(record['file_name']).stem}, FPN vs sequential score {ranking[0]}", flush=True)
            candidates.append(dict(ranking=ranking, file_name=record['file_name'], position=int(position), cars=cars,
                                   small_people=people, trajectory=int(trajectory_ids[position]), results=predictions_by_method))
    ranked = sorted(candidates,key=lambda row:row['ranking'],reverse=True)
    selected = [ranked[0]]
    other = [row for row in ranked[1:] if Path(row['file_name']).parent!=Path(ranked[0]['file_name']).parent and row['ranking'][0]>0]
    if other:
        selected.append(other[0])
    elif len(ranked)>1 and ranked[1]['ranking'][0]>0:
        selected.append(ranked[1])
    return selected, len(shortlist)


def vector_mask(axis, polygons, color):
    points, commands = [], []
    for polygon in polygons:
        points.extend([*polygon, polygon[0]])
        commands.extend([DrawPath.MOVETO, *([DrawPath.LINETO]*(len(polygon)-1)), DrawPath.CLOSEPOLY])
    if points:
        axis.add_patch(PathPatch(DrawPath(points,commands),facecolor=color,edgecolor='none',alpha=.44))


def fig5(selected, output, *, background=False):
    from PIL import Image

    figure, axes = canvas(27*len(selected)+12,nrows=len(selected),ncols=4,squeeze=False)
    figure.subplots_adjust(left=.045,right=.995,top=.80 if len(selected)==2 else .67,bottom=.072,hspace=.44,wspace=.04)
    labels = ('stale','ar','wifo','fpn')
    for number, (group, scene) in enumerate(zip(axes,selected,strict=True)):
        rgb = None
        if background:
            with Image.open(scene['file_name']) as image:
                rgb = np.asarray(image.convert('RGB'))
        for panel, (axis,method,label,color) in enumerate(zip(group, VISUAL_METHODS,VISUAL_LABELS,labels,strict=True)):
            axis.set_facecolor(COLORS['tint'])
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlim(0,2048)
            axis.set_ylim(1024,0)
            axis.set_aspect('equal')
            axis.spines[:].set_visible(False)
            axis.add_patch(Rectangle((1,1),2046,1022,facecolor='none',edgecolor=COLORS['grid'],linewidth=.5,zorder=5))
            color = COLORS[color]
            if rgb is not None:
                axis.imshow(rgb,extent=(0,2048,1024,0),interpolation='antialiased')
            detections = scene['results'][method]['detail']
            for instance in detections:
                vector_mask(axis,instance['polygons'],color)
                left, top, right, bottom = instance['box']
                axis.add_patch(Rectangle((left,top),right-left,bottom-top,facecolor='none',edgecolor=color,linewidth=.55,
                                         linestyle=(0,(2,1.2)) if instance['category']==0 else '-'))
            header = (label+'\n' if number==0 else '')+f'{len(detections)} 个实例'
            axis.text(.5,1.075,header,transform=axis.transAxes,ha='center',va='bottom',fontsize=9)
            if panel==0:
                axis.text(-.035,.51,f'({chr(97+number)})',transform=axis.transAxes,ha='right',va='center',fontsize=9)
    save(figure,output,NAMES[3])


def write_manifest(data, selected, pool_size, args):
    rows = ['# 《通信学报》配图数据清单','',f'实验数据锁定 Git 提交 `{REVISION}`。以下均为原实验分数或本地复跑结果。',
            '图宽 170 mm（通栏），PNG 300 DPI，PDF 内嵌 TrueType 字体；中/英文字体为 '+args.chinese_font+' / '+args.latin_font+'。',
            '按本次版式要求去除顶/右框；期刊制图说明中的四边框要求与此不同，若编辑部要求四边框，应在终排时调整。','',
            '| 图 | 数据与统计口径 |','|---|---|',
            f'| 图 2 | `{RESULT2}` 的 C48 过时 CSI、AR(4)、WiFo 顺序及 Perfect CSI；`{RESULT3}` 的 FPN 敏感度。每点均为 500 张 Cityscapes 官方验证集的实例 Mask AP。Perfect CSI 虚线取同 8 条件均值 {data["perfect"]:.2f}，不等于无噪声链路。 |',
            f'| 图 3 | `{RESULT3}` 和 `{ADAPTER}`，各方法均为 C48 的 8 条件等权均值。左图纵轴从 27.5 起，8/8、6/8 表示各自较前一方法提高的条件数，不是误差棒；右图箭头为 FPN → BF16 微调，特征 MSE 下降而 Mask AP −0.12 点。随机重排增益包含完整重排，不能单独归因于相邻深衰落。 |',
            f'| 图 4 | `{RATE}`，Δ=6 的 D5/D17 × 10/15 dB 四条件等权均值。横轴仅量化载荷，不含导频和元数据；C24+FPN 相对 C48 顺序的均值差 {data["half_rate_gap"]:+.2f} 点，并在 {data["half_rate_wins"]}/4 匹配条件占优。 |',
            '| 图 5 | D17／导频 10 dB／Δ=6、C48，复用原图像–轨迹索引、预设 FPN 排名和数据噪声。四法均只显示检测置信度 ≥0.35 的实例，框虚线为行人；实例数含误检，不是单图 AP。PDF 中掩码轮廓和检测框均为矢量，仓库版不含 Cityscapes 原图像素。 |','']
    rows += [' | '.join(f'图 {number} [{file_type.upper()}]({name}.{file_type})'
                        for number, name in enumerate(NAMES if selected else NAMES[:3], start=2)
                        for file_type in ('png', 'pdf')), '']
    if selected:
        rows += [f'图 5 从 500 张验证图中按 GT 实例筛选车辆 ≥8、小行人 ≥3（100–2,500 像素），取密度排名前 {pool_size} 张，'
                 '按 FPN 相对 WiFo 的同类 IoU>0.5 命中差（行人双权重）排序，并优先选不同城市的正差图。'
                 '这是有意选择的定性案例，不能代表全验证集；标签仅用于筛选，不进入模型。下列均为真实复跑：','',
                 '| 子图 | 验证图 ID | 索引（从 0 起）/ D17 轨迹 | 车辆 / 小行人 GT | 四法显示实例数 |',
                 '|---|---|---|---:|---|']
        for number, scene in enumerate(selected):
            counts = ' / '.join(str(len(scene['results'][method]['detail'])) for method in VISUAL_METHODS)
            rows.append(f'| ({chr(97+number)}) | `{Path(scene["file_name"]).stem}` | {scene["position"]} / {scene["trajectory"]} | {scene["cars"]} / {scene["small_people"]} | {counts} |')
        rows += ['', '原图叠加版仅供本地版面核对，默认生成到 `runs/paper-figures-cn/`，请勿提交；其 PDF 仅背景为栅格。']
    else:
        rows += ['本次仅生成统计图；图 5 需用完整运行命令生成。']
    rows += ['', '复现（Windows，需本地正式评估环境，默认读取阶段二的 Detectron2、SoM-MIMO 和 Cityscapes 联接）：','',
             '```powershell',
             "& 'runs/stage2/venv/Scripts/python.exe' scripts/generate_paper_figures_cn.py"+
             " --checkpoints '<SoM-MIMO 权重目录>' --data-root '<WiFo 测试集目录>' --wifo-root '<WiFo v1 源码目录>'",'```','',
             '仅重画图 2–4 可加 `--quantitative-only`（此模式不覆盖已存在的完整清单）。原图、标注、模型和缓存不进入发布目录。']
    (args.output/'figures_manifest.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stage2 = ROOT/'runs/stage2'
    parser.add_argument('--output',type=Path,default=ROOT/'results/paper_figures_cn')
    parser.add_argument('--private-output',type=Path,default=ROOT/'runs/paper-figures-cn')
    parser.add_argument('--quantitative-only',action='store_true')
    parser.add_argument('--checkpoints',type=Path,default=Path(r'E:\Projects\SoM\SoM-MIMO'))
    parser.add_argument('--data-root',type=Path,default=Path(r'E:\Projects\SoM\dataset\RF-only_channel_dataset_for_WiFo\dataset'))
    parser.add_argument('--wifo-root',type=Path,default=Path(r'E:\Projects\SoM\WiFo'))
    parser.add_argument('--cityscapes',type=Path,default=stage2/'datasets/cityscapes')
    parser.add_argument('--detectron2',type=Path,default=stage2/'upstream/detectron2')
    parser.add_argument('--som',type=Path,default=stage2/'upstream/SoM-MIMO')
    parser.add_argument('--chinese-font', default='SimHei')
    parser.add_argument('--latin-font', default='Times New Roman')
    args = parser.parse_args(argv)
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
    sys.dont_write_bytecode = True
    configure_fonts(args.chinese_font,args.latin_font)
    args.output.mkdir(parents=True,exist_ok=True)
    data = numeric_data()
    for plot in (fig2,fig3,fig4):
        plot(data,args.output)
    if args.quantitative_only:
        if not (args.output/'figures_manifest.md').exists():
            write_manifest(data,[],0,args)
        return
    private = args.private_output.resolve()
    if not private.is_relative_to((ROOT/'runs').resolve()):
        parser.error('--private-output must stay under the ignored runs/ directory')
    private.mkdir(parents=True,exist_ok=True)
    selected, size = get_visual_data(args)
    fig5(selected,args.output)
    fig5(selected,private,background=True)
    (private/'selected_predictions.json').write_text(json.dumps(selected,ensure_ascii=False),encoding='utf-8')
    write_manifest(data,selected,size,args)


if __name__ == '__main__':
    main()
