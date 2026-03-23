# 2nd EBDSC 雷达信号分选项目 - 技术文档

> 本文档旨在为AI代码助手提供完整的项目上下文，以便进行代码优化和改进。

---

## 1. 项目概述

### 1.1 基本信息

- **项目名称**: Wide-Value-Embeddings TCN for Radar Signal Sorting
- **竞赛**: 第二届"火眼金睛"电磁大数据非凡挑战赛 (2nd EBDSC)
- **成绩**: 金奖作品
- **论文**: [WVEmbs with its Masking: A Method For Radar Signal Sorting](http://arxiv.org/abs/2503.13480)

### 1.2 问题定义

**任务类型**: 序列标注 / Token Classification

**输入**: 混叠的雷达脉冲序列
- 每个脉冲包含5个特征: TOA(到达时间), RF(载波频率), PW(脉冲宽度), PA(脉冲幅度), DOA(到达方向)
- 序列长度: 1024个脉冲/样本

**输出**: 每个脉冲的雷达类型标签
- 12种已知雷达类型 (标签1-12)
- 未知信号标记为 "UN"

**核心挑战**: 
从多部雷达混叠的脉冲序列中，正确识别每个脉冲属于哪部雷达。

---

## 2. 问题背景与技术难点

### 2.1 雷达信号分选背景

```
场景描述:
┌─────────────────────────────────────────────────────────────┐
│  电子侦察接收机同时接收多部雷达的信号                        │
│  这些信号在时间上交织在一起，形成混叠脉冲序列                 │
│  目标: 将混叠信号分离，识别每个脉冲的来源雷达                 │
└─────────────────────────────────────────────────────────────┘

信号特征 (PDW - Pulse Descriptor Word):
┌─────────────────────────────────────────────────────────────┐
│  TOA: Time of Arrival     - 脉冲到达时间 (秒)               │
│  RF:  Radio Frequency     - 载波频率               │
│  PW:  Pulse Width         - 脉冲宽度 (μs)                   │
│  PA:  Pulse Amplitude     - 脉冲幅度                    │
│  DOA: Direction of Arrival- 到达方向 (°)                    │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 技术难点

#### 难点1: 数值范围差异巨大

```
问题:
- TOA: 0.0001 ~ 10 秒 (范围: ~10^5)
- RF:  2800 ~ 9600 MHz (范围: ~10^4)
- PW:  1 ~ 40 μs (范围: ~10^2)
- PA:  -50 ~ -10 dB (范围: ~10^2)
- DOA: 0 ~ 90° (范围: ~10^2)

影响:
- 直接输入神经网络会导致数值尺度不平衡
- 小数值特征被淹没
- 模型难以学习数值的"相对大小"关系
```

#### 难点2: 信号特征相似性

```
问题:
- 不同雷达的某些特征可能非常接近
- 例如: 雷达A频率9500MHz, 雷达B频率9510MHz
- 仅靠单一特征难以区分

影响:
- 模型可能过度依赖某些"简单特征"
- 泛化能力差，遇到新场景容易失效
```

#### 难点3: 训练数据与真实场景差异

```
问题:
- 训练数据: 每种信号是"纯净的"（单雷达）
- 真实场景: 多雷达混叠、有噪声、有干扰

影响:
- 模型可能学习到"作弊"特征
- 例如: 根据TOA范围就能判断雷达类型
- 这种特征在混叠场景中完全失效
```

#### 难点4: 长程依赖捕获

```
问题:
- 雷达信号的模式可能跨越数百个脉冲
- 例如: PRI(脉冲重复间隔)模式需要观察多个脉冲才能识别

影响:
- 传统CNN难以捕获长程依赖
- RNN/LSTM计算效率低
```

---

## 3. 核心创新点

### 3.1 宽值域嵌入

**创新点**: 将标量值编码为多尺度周期特征向量

**数学原理**:

```
设输入值为 x, 嵌入维度为 D=128, 步长 d_step=8, 最大模数 M=65536

嵌入公式:
E[x, di+j] = f(x / M^(di/D) + j/d)

其中:
- i ∈ {0, 1, ..., D/d-1}
- j ∈ {1, 2, ..., d}
- f(x) = (x mod 1) × 2 - 1  (周期为1的线性函数)

关键思想:
- 不同维度使用不同的"缩放因子" M^(di/D)
- 低维度: 大缩放因子 → 捕获小尺度变化
- 高维度: 小缩放因子 → 捕获大尺度变化
```

**代码实现** (`my_datastes.py`):

```python
def __getitem__(self, idx):
    positions = self.inputs[idx]  # [1024, 5]
    pe = torch.zeros(1024, 5, 128)
    
    for i in range(self.d_step):
        pe[:, :, i::self.d_step] = (
            positions * self.div_term + 1 / self.d_step * i
        ) % 1 * 2 - 1
    
    return pe, self.targets[idx]
```

**优势**:
1. 多尺度特征: 同时捕获精细和宏观信息
2. 信息分层: 低维度=复杂信息, 高维度=简单信息
3. 支持掩码: 为难样本挖掘创造条件

### 3.2 掩码难样本挖掘

**创新点**: 通过遮蔽"简单特征"，迫使模型学习深层特征

**原理**:

```
观察:
┌─────────────────────────────────────────────────────────────┐
│  WVE嵌入中，高维度包含"平凡特征"(容易学习的特征)            │
│  例如: RF的高维度可以区分频率差异大的雷达                   │
│  但这太简单了，模型会"偷懒"只学这个                         │
└─────────────────────────────────────────────────────────────┘

解决:
┌─────────────────────────────────────────────────────────────┐
│  随机掩码高维度特征，用随机噪声替换                         │
│  迫使模型学习低维度的精细特征和其他特征                     │
└─────────────────────────────────────────────────────────────┘
```

**掩码策略**:

```python
# RF掩码: 遮蔽模数5~60对应的维度
mask_d_min = np.random.randint(self.d_mod(5), self.d_mod(60))
pe[:, 1, mask_d_min:] = torch.rand_like(pe[:, 1, mask_d_min:]) * 2 - 1

# PW掩码: 遮蔽模数6~100对应的维度
mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(100))
pe[:, 2, mask_d_min:] = torch.rand_like(pe[:, 2, mask_d_min:]) * 2 - 1

# DOA掩码: 遮蔽模数6~14对应的维度
mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(14))
pe[:, 4, mask_d_min:] = torch.rand_like(pe[:, 4, mask_d_min:]) * 2 - 1
```

**掩码比例控制**:
- `hard` 参数控制掩码概率 (默认80%)
- 不同特征使用不同的掩码概率

### 3.3 ModernTCN架构

**创新点**: 大核卷积 + 结构重参数化

**架构设计**:

```
ModernTCN Block:
┌─────────────────────────────────────────────────────────────┐
│  输入: [B, M, D, N] (批次, 变量数, 嵌入维度, 序列长度)      │
│                          │                                  │
│                          ▼                                  │
│              ┌───────────────────────┐                      │
│              │  大核深度卷积 (k=51)  │                      │
│              │  + 小核深度卷积 (k=5) │                      │
│              └───────────────────────┘                      │
│                          │                                  │
│                          ▼                                  │
│              ┌───────────────────────┐                      │
│              │  BatchNorm            │                      │
│              └───────────────────────┘                      │
│                          │                                  │
│                          ▼                                  │
│              ┌───────────────────────┐                      │
│              │  FFN1 (变量维度)      │                      │
│              │  groups = nvars       │                      │
│              └───────────────────────┘                      │
│                          │                                  │
│                          ▼                                  │
│              ┌───────────────────────┐                      │
│              │  FFN2 (嵌入维度)      │                      │
│              │  groups = dmodel      │                      │
│              └───────────────────────┘                      │
│                          │                                  │
│                          ▼                                  │
│  输出: [B, M, D, N] + 残差连接                             │
└─────────────────────────────────────────────────────────────┘
```

**结构重参数化**:

```python
def merge_kernel(self):
    """训练后合并大核和小核卷积"""
    # 大核权重 + 小核权重(填充后) = 等效权重
    eq_k, eq_b = self.get_equivalent_kernel_bias()
    self.lkb_reparam = nn.Conv1d(...)
    self.lkb_reparam.weight.data = eq_k
    self.lkb_reparam.bias.data = eq_b
```

**优势**:
1. 大核捕获长程依赖
2. 小核捕获局部模式
3. 训练时表达能力强，推理时速度快

---

## 4. 模块详解

### 4.1 文件结构

```
2nd-EBDSC-main/
├── tcn_pos_all_precluster.py # 主训练脚本（新版：支持baseline/domain_adapt/two_stage）
├── tcn_pos_all.py          # 兼容旧版训练脚本（legacy）
├── ModernTCN.py            # ModernTCN模型定义
├── my_datastes.py          # 数据集类 + WVE嵌入
├── mix_data_pos_all.py     # 数据混合生成
├── my_tools.py             # 工具函数
├── models/                 # 其他模型实现
│   ├── Transformer.py
│   ├── iTransformer.py
│   └── TimesNet.py
├── layers/                 # 网络层实现
│   ├── Embed.py
│   ├── SelfAttention_Family.py
│   └── Transformer_EncDec.py
├── utils/                  # 工具模块
└── 2nd/                    # 数据目录
    ├── 训练数据集/
    │   └── 信号类型{1-12}训练集.txt
    └── 验证数据集/
        └── 验证集{1-3}.txt
```

### 4.2 数据处理模块 (`mix_data_pos_all.py`)

**核心函数**:

| 函数 | 功能 | 输入 | 输出 |
|:---|:---|:---|:---|
| `read_dfs()` | 读取所有数据文件 | 无 | 12个训练DF, 3个验证DF |
| `mix_data_gen()` | 生成混合数据 | 单类信号列表 | 混合样本列表 |
| `pre_reshape()` | 数据增强 | 单类DF | 增强后的DF |
| `to_dict()` | 特征提取 | DataFrame | 特征数组, 标签数组 |
| `split_label()` | 分离标签 | 混合DF | 按标签分离的DF列表 |

**数据增强策略**:

```python
def pre_reshape(df):
    # 1. 随机截取5秒数据
    cut_len = 5
    start = np.random.uniform(df["TOA"].min(), df["TOA"].max())
    df_scaled = df[(df["TOA"] >= start) & (df["TOA"] <= start + cut_len)]
    
    # 2. 随机信号丢失 (模拟干扰)
    df_scaled = df_scaled.sample(frac=np.random.uniform(0.99, 1))
    
    # 3. 时间尺度变换 (模拟频移)
    df_scaled["TOA"] *= np.clip(np.random.normal(1, 0.2), 0.5, 2)
    
    # 4. 随机时移
    df_scaled["TOA"] += np.clip(np.random.exponential(1), 0, cut_len)
    
    return df_scaled
```

### 4.3 数据集模块 (`my_datastes.py`)

**类结构**:

```python
class MyDataSet(Data.Dataset):
    def __init__(self, inputs, targets, hard=None, pos_d=128, f_mask=None):
        self.inputs = inputs          # [N, 1024, 5]
        self.targets = targets        # [N, 1024]
        self.hard = hard              # 掩码概率
        self.d_model = pos_d          # 嵌入维度
        self.d_step = 8               # 步长
        self.div_term = ...           # 缩放因子
        self.f_mask = f_mask          # 掩码函数
    
    def __getitem__(self, idx):
        # 1. 宽值域嵌入
        pe = self.wide_value_embedding(self.inputs[idx])
        
        # 2. 掩码难样本挖掘
        if self.hard:
            pe = self.apply_mask(pe)
        
        return pe, self.targets[idx]
```

### 4.4 模型模块 (`ModernTCN.py`)

**类层次结构**:

```
ModernTCNnew
├── Stage (包含多个Block)
│   └── Block (基础构建块)
│       ├── ReparamLargeKernelConv (大核卷积)
│       │   ├── lkb_origin (大核 k=51)
│       │   └── small_conv (小核 k=5)
│       ├── BatchNorm1d
│       ├── FFN1 (变量维度)
│       └── FFN2 (嵌入维度)
└── classificationhead (分类头)
    ├── Dropout
    └── Linear
```

**关键参数**:

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `M` | 5 | 输入变量数 (TOA, RF, PW, PA, DOA) |
| `num_classes` | 12 | 分类数 |
| `D` | 128 | 嵌入维度 |
| `num_layers` | 24 | Block数量 |
| `large_sizes` | 51 | 大核尺寸 |
| `small_size` | 5 | 小核尺寸 |
| `ffn_ratio` | 2 | FFN扩展比例 |
| `head_dropout` | 0.5 | 分类头dropout |

### 4.5 训练模块 (`tcn_pos_all_precluster.py` / `tcn_pos_all.py`)

**训练流程**:

```python
for epoch in range(MAX_TRAIN_EPOCH):
    # 1. 重新生成数据 (每个epoch)
    if epoch % RE_GEN_DATA_EPOCH == 0:
        training_loader, validing_loader = make_loader(BATCH_SIZE, hard=HARD_RATIO*0.01)
    
    # 2. 验证
    model.eval()
    v_loss, t_loss, acc = epoch_test_loss(model, validing_loader, testing_loader_mini)
    
    # 3. 保存最佳模型
    if t_loss < best_loss:
        save_checkpoint(...)
    
    # 4. 训练
    model.train()
    for inputs, labels in training_loader:
        with autocast():  # 混合精度
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    
    # 5. 学习率调整
    lr_scheduler.step()
```

**关键配置**:

```python
# 模型配置
BATCH_SIZE = 50
NUM_LAYERS = 24
D = 128
HARD_RATIO = 80  # 掩码比例 80%

# 优化器配置
optimizer = AdamW(lr=4e-3)
lr_scheduler = StepLR(step_size=50, gamma=0.5)

# 训练配置
MAX_TRAIN_EPOCH = 400
RE_GEN_DATA_EPOCH = 1  # 每个epoch重新生成数据
```

---

## 5. 数据格式说明

### 5.1 输入数据格式

```
每行一个脉冲，6列数据，空格分隔:
TOA              RF        PW      PA       DOA      TAG
0.0001300808     9593.08   8.99    -21.69   56.97    1
0.0001713429     9593.09   8.56    -19.97   59.09    1
...

列说明:
- TOA: 到达时间 (秒)
- RF: 载波频率
- PW: 脉冲宽度 (μs)
- PA: 脉冲幅度
- DOA: 到达方向 (°)
- TAG: 标签 (1-12)
```

### 5.2 雷达类型分类

| 类型 | 频段 | PW范围 | PRI特征 | 归类 |
|:---:|:---:|:---:|:---|:---|
| 1, 3, 4, 10 | X波段 | 8-10 μs | 稳定 | 常规脉冲雷达 |
| 5, 9 | X波段 | 9-10 μs | 跳频 | 频率捷变雷达 |
| 2, 6, 7 | X波段 | 8-10 μs | 抖动 | PRI抖动雷达 |
| 8, 11 | X波段 | 1-10 μs | 高重频 | 脉冲多普勒雷达 |
| 12 | S波段 | 33-37 μs | 低重频 | 远程监视雷达 |

---

## 6. 评估指标

### 6.1 主要指标

```python
# 精确率 (Precision)
precision = TP / (TP + FP)
# 含义: 预测为某类的样本中，真正是该类的比例

# 召回率 (Recall)
recall = TP / (TP + FN)
# 含义: 某类样本中，被正确预测的比例

# F1分数
F1 = 2 * precision * recall / (precision + recall)
# 含义: 精确率和召回率的调和平均
```

### 6.2 竞赛评分

```
最终评分 = 平均精确率 + 平均召回率

计算方式:
1. 计算每种信号类型的精确率
2. 计算每种信号类型的召回率
3. 所有类型取平均
```

---

## 7. 已知问题与改进方向

### 7.1 代码层面

```
问题1: 硬编码路径
- 数据路径硬编码在代码中
- 建议: 使用配置文件或命令行参数

问题2: 缺少日志系统
- 使用print输出信息
- 建议: 使用logging模块

问题3: 缺少单元测试
- 无测试代码
- 建议: 添加pytest测试

问题4: 内存管理
- 大量数据在内存中处理
- 建议: 使用数据流式处理
```

### 7.2 模型层面

```
改进方向1: 注意力机制
- 当前仅使用TCN
- 可尝试: TCN + 局部注意力

改进方向2: 多任务学习
- 当前仅预测标签
- 可添加: 信号质量评估、未知信号检测

改进方向3: 对比学习
- 增强同类信号的相似性
- 增大不同类信号的差异性

改进方向4: 数据增强
- 当前增强策略有限
- 可添加: 更真实的噪声模型
```

### 7.3 性能优化

```
优化方向1: 混合精度训练
- 已实现，但可进一步优化
- 建议: 使用torch.compile()

优化方向2: 分布式训练
- 当前单GPU训练
- 建议: 支持多GPU/多机训练

优化方向3: 模型压缩
- 当前模型较大
- 建议: 知识蒸馏、量化
```

---

## 8. 快速开始

### 8.1 环境配置

```bash
pip install -r requirements.txt
```

### 8.2 数据准备

```bash
# 下载数据集到 2nd/ 目录
# 链接: https://pan.baidu.com/s/1b_NaT_3QdXsAqGnYn-biAw?pwd=bqri
```

### 8.3 训练

```bash
python tcn_pos_all_precluster.py --mode baseline --cuda 0 --auto_profile_fallback
```

### 8.4 测试

```bash
python run_three_core_baselines.py --cuda 0 --max_epoch 100
```

---

## 9. 参考文献

1. **论文**: [WVEmbs with its Masking: A Method For Radar Signal Sorting](http://arxiv.org/abs/2503.13480)
2. **ModernTCN**: [ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis](https://arxiv.org/abs/2312.08658)
3. **结构重参数化**: [RepVGG: Making VGG-style ConvNets Great Again](https://arxiv.org/abs/2101.03697)

---

## 10. 附录

### A. 命令行参数说明

| 参数 | 类型 | 默认值 | 说明 |
|:---|:---|:---|:---|
| `--cuda` | int | 0 | GPU设备ID |
| `--batch_size` | int | 50 | 批次大小 |
| `--num_layers` | int | 24 | TCN层数 |
| `--ratio` | int | 2 | FFN扩展比例 |
| `--ls` | int | 51 | 大核尺寸 |
| `--ss` | int | 5 | 小核尺寸 |
| `--dp` | float | 0.5 | Dropout比例 |
| `--hard` | int | 80 | 掩码难度比例(%) |
| `--rg` | int | 1 | 数据重新生成周期 |
| `--max_epoch` | int | 400 | 最大训练轮数 |
| `--model` | str | modernTCN | 模型类型 |
| `--fmask` | str | r | 掩码方式 |
| `--learnable_emb` | flag | False | 使用可学习嵌入 |
| `--mix_test` | flag | False | 混入测试集训练 |

### B. 模型输出维度变化

```
输入: [B, 1024, 5, 128]
      ↓ rearrange
[B, 5, 128, 1024]
      ↓ Stage (24个Block)
[B, 5, 128, 1024]
      ↓ rearrange
[B, 640, 1024]
      ↓ permute
[B, 1024, 640]
      ↓ Linear
[B, 1024, 12]
```

### C. 损失函数

```python
def criterion(outputs, targets):
    """
    outputs: [B, 1024, 12] - 模型输出logits
    targets: [B, 1024] - 真实标签 (0-11)
    
    将每个时间点视为独立的12类分类问题
    """
    loss = nn.CrossEntropyLoss()(
        outputs.view(-1, 12),  # [B*1024, 12]
        targets.view(-1)       # [B*1024]
    )
    return loss
```

---

*文档版本: 1.0*
*最后更新: 2024*
*作者: framist - 「电磁利剑 101」战队*
