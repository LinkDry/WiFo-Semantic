# 首轮资料核查

核查日期：2026-12-02。这里区分论文所述、发布目录中可见和本机已经验证的内容。

## 直接证据

| 来源 | 核查结果 | 对本项目的影响 |
|---|---|---|
| [SoM-MIMO，arXiv:2509.02031](https://arxiv.org/html/2509.02031) | V 节使用 Cityscapes、Detectron2 的 R50 Mask R-CNN；冻结 backbone/FPN；对功率归一化 Rayleigh 信道做实验。报告八类实例 mask AP（IoU 0.50 至 0.95）。 | 先建窄带特例和视觉无链路基准。将宽带、过时 CSI 版本标成我们的重实现扩展，不当成原文成绩。要求记录实例分割评估器和数据划分。 |
| [WiFo，arXiv:2412.08908](https://arxiv.org/html/2412.08908) §§2、4 | 明确建模为 MISO-OFDM；`T×K×N_tx`，其中 `K` 是导频采样的频域资源位置。D1–D16 用于预训练及域内评测，D17–D19 的零样本条件是未见载频；论文使用 `(4,4,4)` patch，时间预测设为后半段。 | 不能把论文的零样本结论解读为 `2×2→4×4` MIMO。按 Rx 切片、2 发射天线的对齐/掩码，以及预测步长改变均需实际验证。不能未经确认把导频采样位置当作连续 OFDM 数据子载波。 |
| [WiFo 官方代码](https://github.com/PKU-PCNI/WiFo) 与 [DataLoader](https://github.com/PKU-PCNI/WiFo/blob/313cc09f5576bf4c49c931cd99abb0ac5082d7e1/src/DataLoader.py#L26) | 公开加载器读 `dataset/{id}/X_test.mat` 内 `X_val` 并分为实/虚通道；论文说明 CSI 按数据集预标准化并加入观测噪声。 | 需要检查实际文件的轴、噪声语义、相位及是否可以恢复一致幅度尺度。未核实前不得把 `X_val` 当成无噪物理真值。首轮未下载 MAT 内容。 |
| [WiFo RF-only 公开文件目录](https://huggingface.co/datasets/pku-pcni-lab/RF-only_channel_dataset_for_WiFo/tree/main/dataset) | API 目录中看到了 D1–D18 的测试文件，共约 4.40 GiB；该目录没有 D19。数据卡另列预训练数据入口，未核实其文件清单或可用性。 | 先核查单个样例和真实可用切分。不能断言 D19 在所有入口都不可用，也不能宣布 D1–D19 已齐。 |
| [WiFo-2 官方仓库](https://github.com/PKU-PCNI/WiFo-2) | 发布说明列有推理代码、权重和部分零样本评测集，并列 `D19 → QC19` 映射。 | 可作独立候选；映射不是 WiFo v1 数据兼容性或相干多 Rx 证据。不要混用 v1 和 v2 的数据、模型及指标。WiFo-MUD/AdaLN-Zero 的具体引文暂不认定，待找到可核查的原始来源。 |
| [Cityscapes 下载](https://www.cityscapes-dataset.com/downloads/) / [Detectron2 安装说明](https://detectron2.readthedocs.io/en/latest/tutorials/install.html) | 官网数据下载需登录。Detectron2 文档列出 Linux/macOS。 | 阶段 3 需提供合规取得的 `leftImg8bit` 和 `gtFine` 数据路径；建议在 WSL/Linux 验证环境。不提交原始数据、账号、模型资产或实验缓存。 |

## 最重要的未决证据

1. 有没有保留多 Rx 于同一轨迹、同步采样和相干相位的公开时变 MIMO 数据？每个子载波需要同一时刻的完整矩阵，不能用独立的 MISO 样本补行。
2. 在匹配输入 patch、只用历史统计和统一幅度约定后，冻结 WiFo 能否同时改进 NMSE、预测型 SVD 的 BER 或低尾 SINR？NMSE 不是有效 SINR 或 mask AP 的替代指标。
3. 在同容量、同训练预算下，风险 token 和保守调度能否各自贡献？使用同一预测器和配对实验区分 WiFo 本身的作用。

## 本地资源补充（同日）

- `E:\Projects\SoM\WiFo` 有 v1 源码及各尺寸权重，v1 Base 已用于仿真；`E:\Projects\SoM\WiFo-2` 是另一套资源，本轮未混用。
- `E:\Projects\SoM\dataset\RF-only_channel_dataset_for_WiFo` 本地 `dataset` 含 D1–D18，`dataset4train` 含 D1–D16。另有 WiFo-2 / SoM Challenge 的 D19 文件；仅核对文件存在，不能把它当成已验证的 WiFo v1 或多 Rx 数据。
