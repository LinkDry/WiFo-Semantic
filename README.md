# WiFo-Semantic

研究目标：检验因果 CSI 预测的增益能否传递到高动态链路和下游实例分割。当前已实现物理层诊断，并完成官方 SoM-MIMO C48 权重下的固定 4-bit 量化、QPSK 和原生宽带单流 MRT 评估；尚未训练新模型，也未接入 CA-MCE/MCD。

## 结果快照

- [初始合成 MIMO 物理层](results/stage1-baseline/metrics.csv) · [接入 WiFo 后的指标与图](results/stage1-wifo/)
- [原生 QuaDRiGa MISO 与合成 MIMO 诊断报告](results/stage1-overnight/overnight_report.md)
- [Cityscapes × SoM-MIMO C48 正式报告](results/stage2/stage2_report.md) · [逐条件 CSV](results/stage2/02_fixed_link_cityscapes.csv) · [正式曲线](results/stage2/02_fixed_link_curves.png)
- [阶段 3.1：跨配对复现与零训练映射报告](results/stage3/stage3_step1_report.md) · [逐条件 CSV](results/stage3/evaluations.csv) · [映射曲线](results/stage3/mapping_delta.png)
- [阶段 3.2：随机优先级对照与轻量微调报告](results/stage3-step2/stage3_step2_report.md) · [曲线](results/stage3-step2/priority_and_alignment.png)
- [阶段 4：论文表格与图件](results/paper_summary/paper_tables_and_figures.md) · [三档压缩率全表](results/paper_summary/compression_results.csv) · [负载–Mask AP 矢量图](results/paper_summary/fig_rate_accuracy.pdf)

阶段 2 在 D5/D17 的 8 个配对条件中，WiFo Base 相对 AR(4) 均降低了 BER 和潜变量 MSE，并提高了 Mask AP/AP50；平均 Mask AP 提高 1.46 点。该结果仅对应当前固定图像–轨迹配对的单流回放，不外推到多流 MIMO 或实时传输。

阶段 3.1 的两组新绑定中，WiFo 相对 AR(4) 的 Mask AP 优势在 4/4 个代表性比较中复现。FPN 重构敏感度映射在原配对的 8/8 个条件提高 Mask AP，平均提升 1.60 点；尚未验证该映射能否在新配对上复现。

阶段 3.2 将上述 +1.60 点拆为随机重排的 +1.11 点与 FPN 排序相对随机的 +0.49 点。轻量微调满足显存预算、降低特征 MSE，但相对零训练 FPN 映射的平均 Mask AP 下降 0.12 点，因而不替换零训练主方法。

`results/` 是文档与汇总结果的发布快照；原始数据、标注、权重、上游源码、潜变量缓存与完整运行日志不随仓库分发。复现所需的上游仓库版本与权重哈希见 [阶段记录](progress.md) 和各结果目录。

## 复现阶段 1

使用 Python 3.11、NumPy；导图需要 Matplotlib。可选的 WiFo v1 Base 路径需要本地官方源码和权重，以及兼容的 PyTorch、timm、einops、SciPy。程序不联网或下载资源。本机已用 NumPy 2.4.6、Matplotlib 3.10.8、PyTorch 2.14.0+cu130 验证。

```powershell
Set-Location '<WiFo-Semantic 仓库目录>'
python -m unittest discover -s tests -v
python -m wifo_semantic.benchmark --output runs/stage1-baseline
python -m wifo_semantic.benchmark --wifo-root 'E:\Projects\SoM\WiFo' --device cuda --output runs/stage1-wifo
```

加 `--no-plot` 可只导出 CSV；`--device` 可改为 `cpu`，只影响 WiFo。`--wifo-weights` 可显式指定官方 Base 权重；默认使用给定根目录的 `WiFo/wifo_base.pkl`，并校验 SHA-256。设置 `WIFO_TEST_ROOT`、`WIFO_TEST_WEIGHTS`（可选 `WIFO_TEST_DEVICE=cuda`）可开启真实权重测试。`runs/` 为本地产物，不纳入 Git。

## 实验口径

- 模拟路径的复增益、延迟、到达和离开方向在轨迹内固定。使用双端半波长 ULA、每径收发阵列外积、延迟频域相位和按到达方向投影的多普勒相位。默认 5.9 GHz、120 kHz 子载波间隔、0.5 ms 快照间隔、12 径。按每轨迹的期望路径功率归一化，不根据真实未来帧改幅度。不是 3GPP/QuaDRiGa 仿真；假定 CP 足够，一符号内准静态，不模拟 ICI、FEC 或信令。
- 各方法用相同的发射总功率、发射比特和接收阵元噪声；在统一信道抽样上比较。过时 CSI 复用最近的带噪导频，复数 AR(4) 使用同一段历史、按轨迹共享系数。WiFo 对同步 Rx 逐切片批推理，缩放只用历史 I/Q RMS 并恢复同一尺度；未来半段仅为零占位，不调用上游会再加一次噪声的顶层 `forward`。没有用未来真值做相位补偿。
- 对每个空间流计算实际 SINR `P_s |G_nn|² / (P_s Σ_{j≠n}|G_nj|² + σ²)`，CSV 报告该条件的中位数和平均 IUI。BER 来自预编码、真实矩阵传播、预测型合并和硬判决。实际 SINR 不包含对角项相位旋转造成的判决失配，因此还记录 `median_abs_phase_deg`。`Oracle` 是同架构的完美 CSI 参考，带噪时并非零误码。

## 首轮结果

4×4、32 子载波、256 条轨迹、每条件 1,572,864 bit，数据/导频名义 SNR 15/20 dB。下表取 **90 km/h、0.5 ms**，说明 NMSE 优势未必能传到解调：

| 方法 | NMSE (dB) ↓ | 中位 SINR (dB) ↑ | 平均 IUI (dB) ↓ | BER ↓ |
|---|---:|---:|---:|---:|
| 完美 CSI | −∞ | 10.16 | 近 0（线性） | 8.87% |
| 过时 CSI | +0.19 | −3.42 | −3.52 | 33.86% |
| AR(4) | −10.10 | 4.34 | −11.12 | 16.68% |
| 冻结 WiFo Base | −1.24 | −4.33 | −2.68 | 38.16% |

WiFo 相比过时 CSI 在 15 个速度×延迟组合中有 **13 个 NMSE 更低、7 个 SINR 更高、9 个 BER 更低、0 个平均 IUI 更低**；没有组合在四项中的任一项优于 AR(4)。仅限当前模拟器、输入适配和种子，不是对 WiFo 整体性能的结论。正式依赖 WiFo 前，先跑官方域样本的域内对照，并检查域迁移和相位一致性。

## 复现过夜诊断

本地执行，不需要访问网络。除了上述依赖，还需要用于读取 MATLAB v7.3 `X_val` 的 `h5py`。原始文件只读；选择空的输出目录保留过往结果。

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -m wifo_semantic.overnight --wifo-root '<本地 WiFo v1 源码目录>' --data-root '<QuaDRiGa 测试集目录>' --output runs/stage1-overnight
```

诊断默认使用官方 D1/D5/D17 各 1000 条，并用 512 条合成轨迹做配对消融。执行顺序为官方 MISO → 合成 MIMO → 条件式风险校准 → 汇总报告；测试集不参与条件筛选或校准拟合。`overnight_report.md` 链接各阶段的完整 CSV、配置、图表和决策依据。旧版 `benchmark` 仍保留最初的输入适配，以便复现阶段 1；新诊断中的 `WiFo` 与 `WiFo_legacy` 用于显式区分适配方式。

## 阶段 2：无链路 Cityscapes 上界对照

使用 Cityscapes 专用的 Detectron2 R50-FPN 权重。数据根目录应包含完整的 `leftImg8bit/val` 和 `gtFine/val`（500 对图像与 `*_gtFine_instanceIds.png`，不需要训练集）。以下在本地已配置的隔离环境中运行：

```powershell
Set-Location '<WiFo-Semantic 仓库目录>'
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'runs\stage2\venv\Scripts\python.exe' -m wifo_semantic.stage2_vision --cityscapes '<Cityscapes 数据根目录>'
```

正式数据模式输出 `runs/stage2/01_no_link_cityscapes.json`。`--smoke` 只测合成输入的推理路径、耗时和显存，输出 `01_no_link_smoke.json`，不计算 AP。Windows batch 1、FP32、分配器上限 10 GiB（必要时按启动时空闲显存下调）。本机 `runs/stage2/datasets/cityscapes` 已通过目录联接映射原始数据。

无链路基线完成后，使用发布方授权的 C48 权重跑固定量化链路：

```powershell
& 'runs\stage2\venv\Scripts\python.exe' -m wifo_semantic.stage2_link --checkpoint '<授权的 SoM_MIMO_C48.pth 路径>' --data-root 'E:\Projects\SoM\dataset\RF-only_channel_dataset_for_WiFo\dataset' --wifo-root 'E:\Projects\SoM\WiFo'
```

正式运行产出报告 `runs/stage2/stage2_report.md`。`--preflight-baseband` 不需要 C48，使用相同官方 CSI 但传输合成特征，只验证基带并产生独立的结果表，不生成 AP。

已有正式结果时，`--resume` 检查 C48 哈希、随机种子和图像–轨迹配对后仅补跑缺失组合，不重跑无链路或已保存的无误码对照。可同时用 `--reuse-latents --verify-cached-control` 在项目内缓存发射特征，并在正式续跑前验证全 500 张的缓存评分与原无误码对照一致；不要并发运行两个写同一输出目录的评估进程。

## 阶段 3.1：配对复现与零训练映射

在同一个 Cityscapes 根目录下提供 `leftImg8bit/train` 和阶段二验证入口。复用阶段二的正式 CSV、配对清单及验证过的 `02_tx_latents.npy`，对两组新配对做复现；通道排序只使用 `train` 图像，不需要训练标注。执行时不更新任何模型权重：

```powershell
& 'runs\stage2\venv\Scripts\python.exe' -m wifo_semantic.stage3_step1 --checkpoint '<本地 SoM_MIMO_C48.pth>' --data-root '<QuaDRiGa 测试集目录>' --wifo-root '<本地 WiFo v1 源码目录>'
```

`runs/stage3/evaluations.csv` 逐组合落盘；使用相同清单再次运行可续跑未完成组合。结果报告为 `runs/stage3/stage3_step1_report.md`，包含正式配对与映射结果、预算、校准清单及后续微调建议。

## 阶段 3.2：随机映射对照与轻量信道对齐

复用阶段二、三的本地产物，先评估 3 种固定随机通道优先级，再进行全分辨率 BF16 显存冒烟及小规模训练。`--train-csi-root` 是 D1 和 D5 的本地官方 `dataset4train` 目录，与 `--data-root` 的官方测试目录不同。

```powershell
$stage2Python = 'runs\stage2\venv\Scripts\python.exe'
$checkpoint = '<本地 SoM_MIMO_C48.pth>'
$testCSI = '<QuaDRiGa 测试集目录>'
$trainCSI = '<QuaDRiGa dataset4train 目录>'
$wifo = '<本地 WiFo v1 源码目录>'
& $stage2Python -m wifo_semantic.stage3_step1 --random-control --checkpoint $checkpoint --data-root $testCSI --wifo-root $wifo
& $stage2Python -m wifo_semantic.stage3_train --checkpoint $checkpoint --data-root $testCSI --train-csi-root $trainCSI --wifo-root $wifo
& $stage2Python -m wifo_semantic.stage3_step2_report
```

微调仅优化 CA-MCE/CA-MCD 的残差参数，使用真实预测误差驱动的硬数字链路和冻结 FPN 蒸馏。阶段 3.1 的敏感度映射固定不变。图像按城市隔离；D17 不参与训练和选模。运行输出和适配器权重留在 `runs/`；仅将汇总表、配置、报告与曲线发布到 `results/`。

## 阶段 4：论文汇总

复用阶段二的图像与信道绑定、阶段三的同一批无标签校准图，纯推理评估官方 C12/C24 checkpoint。C48 使用此前的 500 图正式结果。生成的 [论文表格与图件](results/paper_summary/paper_tables_and_figures.md) 区分频点重排与语义排序、通信负载与本机串行计算时延。

```powershell
$stage2Python = 'runs\stage2\venv\Scripts\python.exe'
$assets = @('--checkpoints', '<包含三个官方 SoM-MIMO 权重的目录>', '--wifo-root', '<WiFo v1 源码目录>', '--data-root', '<QuaDRiGa 测试集目录>')
& $stage2Python -m wifo_semantic.stage4 @assets
& $stage2Python -m wifo_semantic.stage4_timing @assets
& $stage2Python -m wifo_semantic.stage4_report
```

评估和计时应串行运行，避免争用 GPU。只重新排版已发布的数据时，不需要权重或数据集：`python -m wifo_semantic.stage4_report --raw results/paper_summary --output runs/rebuilt-paper`。实验目录不发布模型、原始数据、目录联接或视觉潜变量。

## 阶段 5：论文增强实验

纯推理复用阶段二 C48 潜变量、固定图像–轨迹配对和本地官方权重。以 D17、Δ=6、导频 10 dB 为锚点，扫描数据 SNR、检验无标签标定规模和随机抽样、对比频点对内高低位次序。详见[完整指标与图件](results/stage5_enhancements/stage5_report.md)。

```powershell
$stage2Python = 'runs\stage2\venv\Scripts\python.exe'
& $stage2Python -m wifo_semantic.stage5  # 如本地路径不同，见 --help
& $stage2Python scripts/generate_stage5_figures.py
```

每次完整评估即时保存到忽略目录 `runs/stage5/`，输入清单一致时可续跑。仅重绘已归档的结果时，使用 `--source results/stage5_enhancements`，无需权重或数据集。
