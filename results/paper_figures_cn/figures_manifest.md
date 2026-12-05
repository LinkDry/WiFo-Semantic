# 《通信学报》配图数据清单

实验数据锁定 Git 提交 `17fc44e630c9952fc35d092581cee9a33aa27968`。以下均为原实验分数或本地复跑结果。
图宽 170 mm（通栏），PNG 300 DPI，PDF 内嵌 TrueType 字体；中/英文字体为 SimHei / Times New Roman。
按本次版式要求去除顶/右框；期刊制图说明中的四边框要求与此不同，若编辑部要求四边框，应在终排时调整。

| 图 | 数据与统计口径 |
|---|---|
| 图 2 | `results/stage2/02_fixed_link_cityscapes.csv` 的 C48 过时 CSI、AR(4)、WiFo 顺序及 Perfect CSI；`results/stage3-step2/random_control_comparison.csv` 的 FPN 敏感度。每点均为 500 张 Cityscapes 官方验证集的实例 Mask AP。Perfect CSI 虚线取同 8 条件均值 32.67，不等于无噪声链路。 |
| 图 3 | `results/stage3-step2/random_control_comparison.csv` 和 `results/stage3-step2/adapter_evaluations.csv`，各方法均为 C48 的 8 条件等权均值。左图纵轴从 27.5 起，括号标出相对前一方法的 Mask AP 差值；右图以顺序映射为基准，分别展示特征 MSE 降幅和 Mask AP 增幅，括号标出 BF16 微调较 FPN 映射低 0.12 点。随机重排增益包含完整重排，不能单独归因于相邻深衰落。 |
| 图 4 | `results/paper_summary/compression_results.csv`，Δ=6 的 D5/D17 × 10/15 dB 四条件等权均值。横轴仅量化载荷，不含导频和元数据；C24+FPN 相对 C48 顺序的均值差 +0.13 点，并在 3/4 匹配条件占优。 |
| 图 5 | D17／导频 10 dB／Δ=6、C48，复用原图像–轨迹索引、预设 FPN 排名和数据噪声。四法均只显示检测置信度 ≥0.35 的实例，框虚线为行人；实例数含误检，不是单图 AP。PDF 中掩码轮廓和检测框均为矢量，仓库版不含 Cityscapes 原图像素。 |

图 2 [PNG](fig2_c48_d5_d17_mask_ap.png) | 图 2 [PDF](fig2_c48_d5_d17_mask_ap.pdf) | 图 3 [PNG](fig3_ablation_decomposition_mse_ap.png) | 图 3 [PDF](fig3_ablation_decomposition_mse_ap.pdf) | 图 4 [PNG](fig4_compression_payload_tradeoff.png) | 图 4 [PDF](fig4_compression_payload_tradeoff.pdf) | 图 5 [PNG](fig5_cityscapes_visual_comparison.png) | 图 5 [PDF](fig5_cityscapes_visual_comparison.pdf)

图 5 从 500 张验证图中按 GT 实例筛选车辆 ≥8、小行人 ≥3（100–2,500 像素），取密度排名前 20 张，按 FPN 相对 WiFo 的同类 IoU>0.5 命中差（行人双权重）排序，并优先选不同城市的正差图。这是有意选择的定性案例，不能代表全验证集；标签仅用于筛选，不进入模型。下列均为真实复跑：

| 子图 | 验证图 ID | 索引（从 0 起）/ D17 轨迹 | 车辆 / 小行人 GT | 四法显示实例数 |
|---|---|---|---:|---|
| (a) | `frankfurt_000001_067295_leftImg8bit` | 234 / 163 | 9 / 19 | 20 / 20 / 27 / 32 |
| (b) | `frankfurt_000001_059119_leftImg8bit` | 204 / 875 | 8 / 15 | 17 / 25 / 24 / 28 |

原图叠加版仅供本地版面核对，默认生成到 `runs/paper-figures-cn/`，请勿提交；其 PDF 仅背景为栅格。

复现（Windows，需本地正式评估环境，默认读取阶段二的 Detectron2、SoM-MIMO 和 Cityscapes 联接）：

```powershell
& 'runs/stage2/venv/Scripts/python.exe' scripts/generate_paper_figures_cn.py --checkpoints '<SoM-MIMO 权重目录>' --data-root '<WiFo 测试集目录>' --wifo-root '<WiFo v1 源码目录>'
```

仅重画图 2–4 可加 `--quantitative-only`（此模式不覆盖已存在的完整清单）。原图、标注、模型和缓存不进入发布目录。

## 阶段 5 补充图

- 图 6：[PNG](fig6_data_snr_robustness.png) / [PDF](fig6_data_snr_robustness.pdf)。来源：`../stage5_enhancements/data_snr_summary.csv`，固定 C48/D17/Δ=6/导频 10 dB，500 图；15 dB 复用锁定记录，其余数据 SNR 实测，随机重排取三个完整种子结果的算术平均。
- 图 7：[PNG](fig7_calibration_stability_and_distribution.png) / [PDF](fig7_calibration_stability_and_distribution.pdf)。来源：`../stage5_enhancements/channel_sensitivity.csv` 和 `calibration_stability.csv`；48 通道按默认敏感度降序，12 图附近的附加标记表示三次单独重抽。
- 仅重绘这两图：`python scripts/generate_stage5_figures.py --source results/stage5_enhancements`。不需要权重、原图或缓存。
