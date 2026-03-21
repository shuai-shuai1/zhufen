# UMAP+HDBSCAN预分选与深度学习两阶段分类集成方案

## 一、项目背景与目标

### 1.1 当前状态
- **现有深度学习模型**：ModernTCN + Wide-Value-Embeddings (WVE)
- **当前验证准确率**：85%-90%
- **现有聚类算法**：UHD目录中的UMAP+HDBSCAN优化算法

### 1.2 核心问题：训练-验证域差异

#### 数据分布差异分析

| 对比项 | 训练集 | 验证集 | 差异影响 |
|--------|--------|--------|----------|
| 信号类型 | 单类纯净信号 | 多类交错信号 | **严重** |
| 噪声 | 无 | 高斯噪声 + 参数误差 | **严重** |
| 信噪比 | 无限大 | 5dB（低信噪比） | **严重** |
| 信号重叠 | 无 | 严重重叠 | **严重** |
| 丢失/异常 | 无 | 存在 | 中等 |
| 参数测量误差 | 无 | 存在 | 中等 |

#### 验证集难度分级

| 测试集 | 难度 | 信号类型 | 脉冲数量 | 特点 |
|--------|------|----------|----------|------|
| 测试集I | 简单 | 4种（ID: 0,2,5,7） | 999,038 | 低重叠密度 |
| 测试集II | 一般 | 8种（ID: 0,1,2,4,5,6,7,8） | 1,762,620 | 中等重叠密度 |
| 测试集III | 复杂 | 12种全部 | 2,579,053 | 严重重叠 |

#### 过拟合原因诊断

```
训练数据特征：纯净单类 → 模型学习到的是"理想模式"
验证数据特征：噪声交错 → 模型无法泛化到"真实场景"
结果：训练准确率高，验证准确率低
```

### 1.3 目标
- **主要目标**：验证准确率超过92%
- **核心思路**：
  1. **域适应数据增强**：让训练数据更接近验证数据分布
  2. **预分选模块**：用聚类算法先分离交错信号，降低深度学习难度
  3. **两阶段分类架构**：聚类预分选 + 深度学习精细分类

### 1.4 核心创新点
1. **域适应数据增强**：模拟验证集的噪声、重叠、误差特性
2. **两阶段分类架构**：聚类预分选 + 深度学习精细分类
3. **自适应聚类**：根据数据特征动态调整聚类数量
4. **噪声智能处理**：就近分配策略处理噪声点
5. **聚类-深度学习协同优化**：让聚类算法为深度学习提供更好的输入

---

## 二、系统架构设计

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        输入数据                                  │
│              [TOA, RF, PW, PA, DOA, TAG]                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   第一阶段：预分选模块                            │
│                   UMAP+HDBSCAN聚类                               │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐       │
│  │ 物理特征变换   │→│ UMAP降维      │→│ HDBSCAN聚类   │       │
│  │ _physics_     │  │ 2D/3D嵌入     │  │ 自适应参数    │       │
│  │ transform     │  │               │  │               │       │
│  └───────────────┘  └───────────────┘  └───────────────┘       │
│                              │                                   │
│                              ▼                                   │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              噪声处理：就近分配策略                         │  │
│  │              KNN分配噪声点到最近聚类                        │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   聚类结果输出                                   │
│         cluster_labels: [0, 1, 2, ..., K-1] (K个聚类)           │
│         cluster_confidence: 每个样本的聚类置信度                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 第二阶段：深度学习精细分类                        │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐       │
│  │ WVE特征编码   │→│ ModernTCN     │→│ 分类头        │       │
│  │ +聚类特征     │  │ 主干网络      │  │ 12类输出      │       │
│  └───────────────┘  └───────────────┘  └───────────────┘       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      最终输出                                    │
│              12种雷达信号的精细分类结果                          │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流设计

| 阶段 | 输入 | 处理 | 输出 |
|------|------|------|------|
| 原始数据 | TOA, RF, PW, PA, DOA, TAG | 数据加载 | DataFrame |
| 预分选 | 原始特征 | UMAP+HDBSCAN | 聚类标签 + 置信度 |
| 特征融合 | 原始特征 + 聚类结果 | WVE编码 | 增强特征向量 |
| 深度学习 | 增强特征 | ModernTCN | 12类分类结果 |

---

## 三、域适应数据增强方案（核心解决方案）

### 3.1 问题根源

训练集是纯净单类信号，验证集是噪声交错信号，导致严重的域偏移问题。

### 3.2 域适应数据增强策略

#### 3.2.1 噪声注入增强

```python
class DomainAdaptiveNoise:
    """
    域适应噪声注入
    模拟验证集的5dB信噪比特性
    """
    
    def __init__(self, target_snr=5.0):
        self.target_snr = target_snr
    
    def add_noise(self, signal, snr_db):
        """添加高斯噪声"""
        signal_power = np.var(signal)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.random.normal(0, np.sqrt(noise_power), len(signal))
        return signal + noise
    
    def transform(self, df):
        """对RF, PW, PA, DOA添加噪声"""
        df = df.copy()
        for col in ['RF', 'PW', 'PA', 'DOA']:
            df[col] = self.add_noise(df[col].values, self.target_snr)
        return df
```

#### 3.2.2 参数测量误差模拟

```python
class MeasurementError:
    """
    模拟参数测量误差
    包括：系统误差 + 随机误差
    """
    
    def __init__(self, error_ratio=0.05):
        self.error_ratio = error_ratio
    
    def add_systematic_error(self, signal):
        """系统误差：固定偏移"""
        offset = np.random.uniform(-0.1, 0.1) * np.mean(signal)
        return signal + offset
    
    def add_random_error(self, signal):
        """随机误差：高斯扰动"""
        error = np.random.normal(0, self.error_ratio * np.std(signal), len(signal))
        return signal + error
    
    def transform(self, df):
        df = df.copy()
        for col in ['RF', 'PW', 'PA', 'DOA']:
            df[col] = self.add_systematic_error(df[col].values)
            df[col] = self.add_random_error(df[col].values)
        return df
```

#### 3.2.3 信号丢失模拟

```python
class SignalLoss:
    """
    模拟信号丢失
    随机丢弃一定比例的脉冲
    """
    
    def __init__(self, loss_rate=0.1):
        self.loss_rate = loss_rate
    
    def transform(self, df):
        df = df.copy()
        mask = np.random.random(len(df)) > self.loss_rate
        return df[mask].reset_index(drop=True)
```

#### 3.2.4 多信号交错模拟

```python
class SignalInterleaving:
    """
    模拟多信号交错
    将多个单类信号混合成时间交错的脉冲流
    """
    
    def __init__(self, n_signals_range=(4, 12)):
        self.n_signals_range = n_signals_range
    
    def interleave(self, df_list, noise_level=0.2):
        """
        将多个信号交错混合
        
        Args:
            df_list: 多个信号DataFrame列表
            noise_level: 噪声水平，影响参数扰动程度
        """
        n_signals = np.random.randint(*self.n_signals_range)
        selected_dfs = random.sample(df_list, min(n_signals, len(df_list)))
        
        # 对每个信号进行参数扰动
        perturbed_dfs = []
        for df in selected_dfs:
            df_perturbed = self._perturb_signal(df, noise_level)
            perturbed_dfs.append(df_perturbed)
        
        # 按TOA排序合并
        mixed_df = pd.concat(perturbed_dfs, ignore_index=True)
        mixed_df = mixed_df.sort_values('TOA').reset_index(drop=True)
        
        return mixed_df
    
    def _perturb_signal(self, df, noise_level):
        """对单个信号进行参数扰动"""
        df = df.copy()
        
        # RF变换：参考测试集最大值范围
        df['RF'] = df['RF'] * np.random.uniform(0.8, 1.2) + np.random.uniform(-100, 100) * noise_level
        
        # PW变换
        df['PW'] = df['PW'] * np.random.uniform(0.5, 2.0) + np.random.uniform(-5, 5) * noise_level
        
        # DOA变换
        df['DOA'] = df['DOA'] + np.random.uniform(-30, 30) * noise_level
        
        # TOA偏移（模拟不同发射时间）
        df['TOA'] = df['TOA'] + np.random.uniform(0, 5)
        
        return df
```

#### 3.2.5 综合域适应数据增强器

```python
class DomainAdaptiveAugmentor:
    """
    综合域适应数据增强器
    将上述所有增强策略组合使用
    """
    
    def __init__(self, 
                 target_snr=5.0,
                 error_ratio=0.05,
                 loss_rate_range=(0.05, 0.15),
                 n_signals_range=(4, 12)):
        
        self.noise_injector = DomainAdaptiveNoise(target_snr)
        self.error_simulator = MeasurementError(error_ratio)
        self.loss_simulator = SignalLoss()
        self.interleaver = SignalInterleaving(n_signals_range)
        self.loss_rate_range = loss_rate_range
    
    def augment_training_data(self, df_list, difficulty='medium'):
        """
        生成域适应训练数据
        
        Args:
            df_list: 训练数据DataFrame列表（12个单类信号）
            difficulty: 'easy', 'medium', 'hard' 对应三个测试集难度
        
        Returns:
            增强后的混合信号DataFrame
        """
        # 根据难度设置参数
        if difficulty == 'easy':
            n_signals = np.random.randint(4, 6)
            noise_level = 0.1
            loss_rate = 0.05
        elif difficulty == 'medium':
            n_signals = np.random.randint(6, 10)
            noise_level = 0.2
            loss_rate = 0.1
        else:  # hard
            n_signals = np.random.randint(10, 13)
            noise_level = 0.3
            loss_rate = 0.15
        
        # 1. 信号交错
        selected_dfs = random.sample(df_list, n_signals)
        mixed_df = self.interleaver.interleave(selected_dfs, noise_level)
        
        # 2. 添加噪声
        mixed_df = self.noise_injector.transform(mixed_df)
        
        # 3. 添加测量误差
        mixed_df = self.error_simulator.transform(mixed_df)
        
        # 4. 模拟信号丢失
        self.loss_simulator.loss_rate = loss_rate
        mixed_df = self.loss_simulator.transform(mixed_df)
        
        return mixed_df
    
    def generate_training_batch(self, df_list, batch_size=100, 
                                 window_size=1024, difficulty='mixed'):
        """
        生成一批训练数据窗口
        
        Args:
            df_list: 训练数据DataFrame列表
            batch_size: 批次大小
            window_size: 时间窗口大小
            difficulty: 'easy', 'medium', 'hard', 'mixed'
        
        Returns:
            窗口数据列表
        """
        windows = []
        
        for _ in range(batch_size):
            # 确定当前样本的难度
            if difficulty == 'mixed':
                diff = random.choice(['easy', 'medium', 'hard'])
            else:
                diff = difficulty
            
            # 生成增强数据
            mixed_df = self.augment_training_data(df_list, diff)
            
            # 随机截取窗口
            if len(mixed_df) >= window_size:
                start = random.randint(0, len(mixed_df) - window_size)
                window = mixed_df.iloc[start:start+window_size]
                windows.append(window)
        
        return windows
```

### 3.3 修改现有数据生成流程

修改 `mix_data_pos_all.py` 中的数据生成函数：

```python
def mix_data_gen_domain_adaptive(df_list, size_1, size_2, 
                                  difficulty='mixed',
                                  use_domain_adaptive=True):
    """
    域适应数据生成
    
    Args:
        df_list: 训练数据列表
        size_1, size_2: 数据量参数
        difficulty: 难度级别
        use_domain_adaptive: 是否使用域适应增强
    """
    if not use_domain_adaptive:
        return mix_data_gen(df_list, size_1, size_2)
    
    augmentor = DomainAdaptiveAugmentor(
        target_snr=5.0,
        error_ratio=0.05,
        loss_rate_range=(0.05, 0.15),
        n_signals_range=(4, 12)
    )
    
    windows = augmentor.generate_training_batch(
        df_list, 
        batch_size=size_1 * size_2,
        window_size=WINDOW_SIZE,
        difficulty=difficulty
    )
    
    # 转换为模型输入格式
    mixed_windows = []
    for window in windows:
        m2, m3 = to_dict(window, reshap=True, noise_snr=5.0)
        mixed_windows.append([m2, m3])
    
    return mixed_windows
```

### 3.4 渐进式训练策略

```python
class ProgressiveTraining:
    """
    渐进式训练策略
    从简单到困难逐步增加数据复杂度
    """
    
    def __init__(self, total_epochs=400):
        self.total_epochs = total_epochs
        self.stages = [
            (0, 100, 'easy'),      # 0-100 epoch: 简单数据
            (100, 250, 'medium'),  # 100-250 epoch: 中等数据
            (250, 400, 'hard'),    # 250-400 epoch: 困难数据
        ]
    
    def get_difficulty(self, epoch):
        """根据epoch获取当前训练难度"""
        for start, end, difficulty in self.stages:
            if start <= epoch < end:
                return difficulty
        return 'hard'
    
    def get_difficulty_ratio(self, epoch):
        """获取难度混合比例（过渡期）"""
        if epoch < 80:
            return {'easy': 1.0, 'medium': 0.0, 'hard': 0.0}
        elif epoch < 100:
            return {'easy': 0.5, 'medium': 0.5, 'hard': 0.0}
        elif epoch < 230:
            return {'easy': 0.0, 'medium': 1.0, 'hard': 0.0}
        elif epoch < 250:
            return {'easy': 0.0, 'medium': 0.5, 'hard': 0.5}
        else:
            return {'easy': 0.0, 'medium': 0.0, 'hard': 1.0}
```

### 3.5 域适应效果预期

| 增强策略 | 解决的问题 | 预期提升 |
|----------|------------|----------|
| 噪声注入 | 信噪比差异 | +3-5% |
| 参数误差 | 测量误差 | +1-2% |
| 信号丢失 | 脉冲丢失 | +1-2% |
| 多信号交错 | 信号重叠 | +5-8% |
| 渐进训练 | 训练稳定性 | +1-2% |
| **综合效果** | **域偏移** | **+10-15%** |

---

## 四、关键模块实现方案

### 4.1 预分选模块改进

#### 3.1.1 需要创建的新文件
```
e:\test2\2nd-EBDSC-main\
├── precluster/
│   ├── __init__.py
│   ├── precluster_module.py      # 预分选主模块
│   ├── adaptive_hdbscan.py       # 自适应HDBSCAN
│   ├── noise_handler.py          # 噪声处理器
│   └── cluster_confidence.py     # 聚类置信度计算
```

#### 3.1.2 核心类设计

**PreclusterModule类** - 预分选主模块：
```python
class PreclusterModule:
    """
    预分选模块：将UMAP+HDBSCAN聚类结果与深度学习集成
    
    主要功能：
    1. 对输入数据进行聚类预分选
    2. 处理噪声点（就近分配策略）
    3. 计算聚类置信度
    4. 输出聚类特征供深度学习使用
    """
    
    def __init__(self, 
                 target_clusters=12,
                 noise_strategy='knn_assign',
                 confidence_threshold=0.5):
        self.target_clusters = target_clusters
        self.noise_strategy = noise_strategy
        self.confidence_threshold = confidence_threshold
        self.reducer = None      # UMAP降维器
        self.clusterer = None    # HDBSCAN聚类器
        self.scaler = None       # 数据标准化器
        
    def fit(self, X, hint_noise_level=None):
        """训练预分选模型"""
        # 1. 物理特征变换
        X_feat = self._physics_transform(X)
        
        # 2. 数据标准化
        X_scaled = self.scaler.fit_transform(X_feat)
        
        # 3. UMAP降维
        X_emb = self.reducer.fit_transform(X_scaled)
        
        # 4. HDBSCAN聚类（自适应参数）
        self.clusterer = self._adaptive_hdbscan(X_emb, hint_noise_level)
        
        # 5. 处理噪声点
        labels = self._handle_noise(X_emb, self.clusterer.labels_)
        
        return labels
    
    def transform(self, X):
        """对新数据进行聚类预测"""
        X_feat = self._physics_transform(X)
        X_scaled = self.scaler.transform(X_feat)
        X_emb = self.reducer.transform(X_scaled)
        
        # 使用approximate_predict进行预测
        labels, strengths = hdbscan.approximate_predict(
            self.clusterer, X_emb)
        
        # 处理噪声点
        labels = self._handle_noise(X_emb, labels)
        
        # 计算置信度
        confidence = self._compute_confidence(X_emb, labels, strengths)
        
        return labels, confidence
    
    def _handle_noise(self, X_emb, labels):
        """
        噪声处理：就近分配策略
        将标签为-1的噪声点分配到最近的聚类
        """
        noise_mask = labels == -1
        if not np.any(noise_mask):
            return labels
            
        # 使用KNN将噪声点分配到最近的聚类
        knn = KNeighborsClassifier(n_neighbors=5)
        valid_mask = ~noise_mask
        knn.fit(X_emb[valid_mask], labels[valid_mask])
        labels[noise_mask] = knn.predict(X_emb[noise_mask])
        
        return labels
    
    def _compute_confidence(self, X_emb, labels, strengths):
        """计算每个样本的聚类置信度"""
        confidence = np.zeros(len(labels))
        
        # 基于HDBSCAN的成员强度
        confidence = strengths
        
        # 基于到聚类中心的距离
        for label in np.unique(labels):
            mask = labels == label
            center = X_emb[mask].mean(axis=0)
            distances = np.linalg.norm(X_emb[mask] - center, axis=1)
            max_dist = distances.max() + 1e-6
            confidence[mask] *= (1 - distances / max_dist)
        
        return confidence
```

**AdaptiveHDBSCAN类** - 自适应参数选择：
```python
class AdaptiveHDBSCAN:
    """
    自适应HDBSCAN聚类器
    根据数据特征自动调整聚类参数
    """
    
    def __init__(self, target_clusters=12):
        self.target_clusters = target_clusters
        
    def fit_predict(self, X_emb, hint_noise_level=None):
        """自适应聚类"""
        est_noise = 0.0 if hint_noise_level is None else float(hint_noise_level)
        
        # 根据噪声水平选择参数
        if est_noise < 0.1:
            params = self._get_clean_params()
        elif est_noise < 0.35:
            params = self._get_normal_params()
        else:
            params = self._get_complex_params()
        
        # 网格搜索最优参数
        best_labels = None
        best_score = -float('inf')
        
        for mcs in params['min_cluster_sizes']:
            for ms in params['min_samples_list']:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=mcs,
                    min_samples=ms,
                    prediction_data=True
                )
                labels = clusterer.fit_predict(X_emb)
                
                # 评估聚类质量
                score = self._evaluate_clustering(
                    labels, clusterer, self.target_clusters)
                
                if score > best_score:
                    best_score = score
                    best_labels = labels
                    best_clusterer = clusterer
        
        return best_clusterer, best_labels
```

### 3.2 深度学习模块适配

#### 3.2.1 数据集类修改

修改 `my_datastes.py` 中的 `MyDataSet` 类：

```python
class MyDataSetWithCluster(Data.Dataset):
    """
    增强数据集：包含聚类特征的数据集
    """
    
    def __init__(self, inputs, targets, cluster_labels=None, 
                 cluster_confidence=None, hard=None, pos_d=128):
        super().__init__()
        self.inputs = inputs
        self.targets = targets
        self.cluster_labels = cluster_labels
        self.cluster_confidence = cluster_confidence
        self.hard = hard
        self.pos_d = pos_d
        
        # WVE编码相关参数
        self.d_model = pos_d
        self.d_step = 8
        self.div_term = 1. / (65536 ** (torch.arange(0, self.d_model, self.d_step) / self.d_model))
        
    def __getitem__(self, idx):
        positions = self.inputs[idx]  # [1024, 5]
        win_size, input_channels = positions.size()
        
        # WVE编码
        pe = self._wve_encode(positions)
        
        # 添加聚类特征
        if self.cluster_labels is not None:
            cluster_feat = self._encode_cluster_feature(
                self.cluster_labels[idx],
                self.cluster_confidence[idx] if self.cluster_confidence is not None else None
            )
            # 将聚类特征作为额外通道
            pe = torch.cat([pe, cluster_feat], dim=1)  # [1024, 6, 128]
        
        return pe, self.targets[idx]
    
    def _encode_cluster_feature(self, cluster_label, confidence):
        """
        将聚类标签编码为特征向量
        使用one-hot编码 + 置信度加权
        """
        feat = torch.zeros(1, self.d_model)
        
        # One-hot编码聚类标签
        cluster_onehot = torch.zeros(self.target_clusters)
        cluster_onehot[cluster_label] = 1.0
        
        # 如果有置信度，进行加权
        if confidence is not None:
            cluster_onehot *= confidence
        
        # 扩展到d_model维度
        feat[0, :self.target_clusters] = cluster_onehot
        
        return feat
    
    def _wve_encode(self, positions):
        """Wide-Value-Embeddings编码"""
        pe = torch.zeros(positions.size(0), 5, self.d_model)
        positions = positions.unsqueeze(-1)
        
        for i in range(self.d_step):
            pe[:, :, i::self.d_step] = (
                positions * self.div_term + 1 / self.d_step * i) % 1 * 2 - 1
        
        return pe
```

#### 3.2.2 模型修改

修改 `ModernTCN.py` 以支持聚类特征输入：

```python
class ModernTCNwithCluster(nn.Module):
    """
    支持聚类特征的ModernTCN模型
    """
    
    def __init__(self, input_channels=5, output_classes=12, 
                 cluster_embed_dim=128, **kwargs):
        super().__init__()
        
        # 聚类特征嵌入层
        self.cluster_embed = nn.Sequential(
            nn.Linear(1, cluster_embed_dim // 2),
            nn.ReLU(),
            nn.Linear(cluster_embed_dim // 2, cluster_embed_dim)
        )
        
        # 置信度嵌入层
        self.confidence_embed = nn.Sequential(
            nn.Linear(1, cluster_embed_dim // 4),
            nn.ReLU(),
            nn.Linear(cluster_embed_dim // 4, cluster_embed_dim // 2)
        )
        
        # 原始ModernTCN主干
        self.backbone = ModernTCNnew(
            input_channels=input_channels,
            output_classes=output_classes,
            **kwargs
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(cluster_embed_dim + cluster_embed_dim // 2, cluster_embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
    def forward(self, x, cluster_label=None, confidence=None):
        """
        前向传播
        x: [batch, seq_len, channels, d_model]
        cluster_label: [batch, seq_len] 聚类标签
        confidence: [batch, seq_len] 聚类置信度
        """
        # 主干网络处理
        backbone_out = self.backbone(x)
        
        # 如果有聚类特征，进行融合
        if cluster_label is not None:
            cluster_feat = self.cluster_embed(cluster_label.unsqueeze(-1))
            if confidence is not None:
                conf_feat = self.confidence_embed(confidence.unsqueeze(-1))
                cluster_feat = torch.cat([cluster_feat, conf_feat], dim=-1)
            
            fused_feat = self.fusion(cluster_feat)
            
            # 与主干输出融合
            backbone_out = backbone_out + fused_feat
        
        return backbone_out
```

### 3.3 训练流程修改

#### 3.3.1 新建训练脚本

创建 `tcn_pos_all_precluster.py`：

```python
# 两阶段分类训练脚本

from precluster import PreclusterModule
from my_datastes import MyDataSetWithCluster
from ModernTCN import ModernTCNwithCluster

def train_two_stage():
    """两阶段分类训练"""
    
    # 第一阶段：预分选模型训练/加载
    precluster = PreclusterModule(
        target_clusters=12,
        noise_strategy='knn_assign',
        confidence_threshold=0.5
    )
    
    # 在训练数据上拟合预分选模型
    train_features = extract_features(df_list)
    precluster.fit(train_features, hint_noise_level=0.2)
    
    # 第二阶段：深度学习模型训练
    model = ModernTCNwithCluster(
        input_channels=5,
        output_classes=12,
        cluster_embed_dim=128,
        D=128,
        ffn_ratio=2,
        num_layers=24
    ).to(device)
    
    # 训练循环
    for epoch in range(MAX_TRAIN_EPOCH):
        # 每个epoch重新生成数据
        d_train = mix_data_gen(df_list, 100, 100, 25, True)
        
        # 提取特征并进行预分选
        inputs, targets = make_data(d_train)
        cluster_labels, confidence = precluster.transform(inputs)
        
        # 创建数据加载器
        train_loader = Data.DataLoader(
            MyDataSetWithCluster(inputs, targets, cluster_labels, confidence),
            batch_size=BATCH_SIZE,
            shuffle=True
        )
        
        # 训练一个epoch
        train_one_epoch(model, train_loader, optimizer, criterion)
        
        # 验证
        validate(model, valid_loader, precluster)
```

---

## 五、实施步骤

### 5.1 第一阶段：域适应数据增强（预计2-3天）⭐核心优先级

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 1.1 | 实现噪声注入模块 | domain_adaptive/noise_injector.py | SNR=5dB噪声测试通过 |
| 1.2 | 实现测量误差模拟 | domain_adaptive/measurement_error.py | 误差范围符合验证集 |
| 1.3 | 实现信号丢失模拟 | domain_adaptive/signal_loss.py | 丢失率5-15%测试通过 |
| 1.4 | 实现多信号交错模块 | domain_adaptive/signal_interleaving.py | 交错数据生成正确 |
| 1.5 | 实现综合增强器 | domain_adaptive/augmentor.py | 三种难度数据生成 |
| 1.6 | 修改数据生成流程 | mix_data_pos_all.py | 域适应数据可用 |
| 1.7 | 验证增强效果 | 测试脚本 | 训练数据分布接近验证集 |

### 5.2 第二阶段：预分选模块搭建（预计1-2天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 2.1 | 创建precluster目录结构 | 目录结构 | 目录存在 |
| 2.2 | 实现PreclusterModule基础类 | precluster_module.py | 单元测试通过 |
| 2.3 | 实现AdaptiveHDBSCAN类 | adaptive_hdbscan.py | 聚类测试通过 |
| 2.4 | 实现NoiseHandler类 | noise_handler.py | 噪声处理测试通过 |
| 2.5 | 实现ClusterConfidence类 | cluster_confidence.py | 置信度计算测试通过 |

### 5.3 第三阶段：数据集适配（预计1天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 3.1 | 修改MyDataSet类 | my_datastes.py | 数据加载正常 |
| 3.2 | 实现聚类特征编码 | _encode_cluster_feature | 特征维度正确 |
| 3.3 | 测试数据流 | 测试脚本 | 数据流完整 |

### 5.4 第四阶段：模型修改（预计1-2天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 4.1 | 修改ModernTCN模型 | ModernTCN.py | 模型前向传播正常 |
| 4.2 | 实现特征融合层 | fusion层 | 融合输出正确 |
| 4.3 | 测试模型兼容性 | 测试脚本 | 可加载预训练权重 |

### 5.5 第五阶段：训练流程集成（预计2-3天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 5.1 | 创建两阶段训练脚本 | tcn_pos_all_precluster.py | 脚本可运行 |
| 5.2 | 实现渐进式训练策略 | ProgressiveTraining | 难度逐步提升 |
| 5.3 | 实现预分选模型保存/加载 | save/load函数 | 模型可持久化 |
| 5.4 | 实现联合训练策略 | 训练循环 | 训练收敛 |
| 5.5 | 实现验证流程 | 验证函数 | 验证指标正确 |

### 5.6 第六阶段：优化与调参（预计3-5天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 5.1 | 聚类参数调优 | 最优参数配置 | 聚类纯度>0.9 |
| 5.2 | 模型超参数调优 | 最优超参数 | 验证准确率提升 |
| 5.3 | 融合策略优化 | 最优融合方案 | 准确率>92% |
| 5.4 | 难样本处理优化 | 改进的hard策略 | 边界样本准确率提升 |

### 4.6 第六阶段：测试与验证（预计1-2天）

| 步骤 | 任务 | 输出 | 验证标准 |
|------|------|------|----------|
| 6.1 | 单元测试 | 测试报告 | 所有测试通过 |
| 6.2 | 集成测试 | 集成测试报告 | 端到端流程正常 |
| 6.3 | 性能测试 | 性能报告 | 准确率>92% |
| 6.4 | 文档编写 | 使用文档 | 文档完整 |

---

## 五、关键技术细节

### 5.1 聚类特征编码策略

```python
def encode_cluster_feature(cluster_label, confidence, num_clusters=12, d_model=128):
    """
    聚类特征编码策略
    
    编码方式：
    1. One-hot编码聚类标签
    2. 置信度加权
    3. 位置编码增强
    """
    # One-hot编码
    onehot = torch.zeros(num_clusters)
    onehot[cluster_label] = 1.0
    
    # 置信度加权
    if confidence is not None:
        onehot = onehot * confidence
    
    # 扩展到d_model维度
    feat = torch.zeros(d_model)
    feat[:num_clusters] = onehot
    
    # 添加位置编码增强
    pos_enc = positional_encoding(cluster_label, d_model)
    feat = feat + pos_enc
    
    return feat
```

### 5.2 两阶段损失函数

```python
class TwoStageLoss(nn.Module):
    """
    两阶段分类损失函数
    
    组成：
    1. 分类损失：交叉熵
    2. 聚类一致性损失：鼓励同一聚类内的样本有相似的预测
    3. 置信度加权：高置信度样本权重更大
    """
    
    def __init__(self, alpha=1.0, beta=0.1, gamma=0.5):
        super().__init__()
        self.alpha = alpha  # 分类损失权重
        self.beta = beta    # 一致性损失权重
        self.gamma = gamma  # 置信度权重
        
    def forward(self, outputs, targets, cluster_labels, confidence):
        # 分类损失
        cls_loss = F.cross_entropy(outputs, targets)
        
        # 聚类一致性损失
        consistency_loss = self._compute_consistency_loss(
            outputs, cluster_labels)
        
        # 置信度加权
        weighted_loss = cls_loss * (1 + self.gamma * confidence.mean())
        
        # 总损失
        total_loss = self.alpha * weighted_loss + self.beta * consistency_loss
        
        return total_loss
    
    def _compute_consistency_loss(self, outputs, cluster_labels):
        """计算聚类一致性损失"""
        loss = 0.0
        for label in torch.unique(cluster_labels):
            mask = cluster_labels == label
            if mask.sum() > 1:
                cluster_outputs = outputs[mask]
                # 鼓励同一聚类内的预测分布相似
                mean_output = cluster_outputs.mean(dim=0)
                loss += F.kl_div(
                    F.log_softmax(cluster_outputs, dim=-1),
                    F.softmax(mean_output, dim=-1),
                    reduction='batchmean'
                )
        return loss
```

### 5.3 自适应聚类参数选择

```python
def get_adaptive_params(X, hint_noise_level=None):
    """
    根据数据特征自适应选择聚类参数
    
    参数选择策略：
    1. 数据规模：样本数量影响min_cluster_size
    2. 噪声水平：影响min_samples和contamination
    3. 数据密度：影响n_neighbors
    """
    n_samples = X.shape[0]
    est_noise = hint_noise_level if hint_noise_level else 0.2
    
    # 基础参数
    base_mcs = max(10, int(0.02 * n_samples))
    base_ms = max(3, int(0.005 * n_samples))
    
    # 根据噪声水平调整
    if est_noise < 0.1:
        # 低噪声：更严格的聚类
        params = {
            'min_cluster_size': [base_mcs, base_mcs * 1.5],
            'min_samples': [base_ms, base_ms * 1.5],
            'n_neighbors': 30,
            'min_dist': 0.0,
            'n_components': 6
        }
    elif est_noise < 0.35:
        # 中等噪声：平衡参数
        params = {
            'min_cluster_size': [base_mcs * 1.5, base_mcs * 2],
            'min_samples': [base_ms * 1.2, base_ms * 1.8],
            'n_neighbors': 20,
            'min_dist': 0.05,
            'n_components': 4
        }
    else:
        # 高噪声：宽松参数
        params = {
            'min_cluster_size': [base_mcs * 2, base_mcs * 3],
            'min_samples': [base_ms * 1.5, base_ms * 2],
            'n_neighbors': 15,
            'min_dist': 0.1,
            'n_components': 2
        }
    
    return params
```

---

## 六、评估指标与验证方案

### 6.1 评估指标

| 指标 | 计算方式 | 目标值 |
|------|----------|--------|
| 验证准确率 | Accuracy | >92% |
| 聚类纯度 | Purity | >0.9 |
| 聚类ARI | Adjusted Rand Index | >0.85 |
| 噪声处理准确率 | 噪声点正确分配比例 | >0.95 |
| 边界样本准确率 | 低置信度样本准确率 | >0.85 |

### 6.2 验证方案

```python
def evaluate_two_stage(model, precluster, test_loader):
    """
    两阶段分类评估
    """
    all_preds = []
    all_targets = []
    all_cluster_labels = []
    all_confidence = []
    
    with torch.no_grad():
        for data, target in test_loader:
            # 第一阶段：预分选
            cluster_label, confidence = precluster.transform(data)
            
            # 第二阶段：深度学习分类
            output = model(data, cluster_label, confidence)
            pred = output.argmax(dim=-1)
            
            all_preds.append(pred)
            all_targets.append(target)
            all_cluster_labels.append(cluster_label)
            all_confidence.append(confidence)
    
    # 计算指标
    accuracy = accuracy_score(all_targets, all_preds)
    cluster_purity = compute_purity(all_cluster_labels, all_targets)
    cluster_ari = adjusted_rand_score(all_targets, all_cluster_labels)
    
    return {
        'accuracy': accuracy,
        'cluster_purity': cluster_purity,
        'cluster_ari': cluster_ari
    }
```

---

## 七、风险与应对策略

### 7.1 潜在风险

| 风险 | 影响 | 应对策略 |
|------|------|----------|
| 聚类错误传播 | 聚类错误影响深度学习 | 置信度加权 + 端到端微调 |
| 聚类数量不匹配 | 聚类数不等于12 | 自适应聚类 + 深度学习校正 |
| 噪声点处理不当 | 噪声点分类错误 | 多策略融合 + 阈值调整 |
| 训练时间增加 | 效率降低 | 预计算聚类 + 缓存机制 |
| 过拟合风险 | 泛化能力下降 | 正则化 + 数据增强 |

### 7.2 回退方案

如果两阶段方案效果不佳，可考虑：
1. **特征增强方案**：仅将聚类结果作为额外特征
2. **后处理方案**：深度学习分类后用聚类结果校正
3. **集成方案**：多个模型投票，聚类结果作为一票

---

## 八、预期效果

### 8.1 准确率提升路径（关键：域适应是核心）

| 阶段 | 预期准确率 | 提升幅度 | 关键因素 |
|------|------------|----------|----------|
| Baseline | 85-90% | - | 现有模型（存在域偏移问题） |
| **+域适应数据增强** | **90-93%** | **+5-8%** | **解决训练-验证域差异（核心）** |
| +预分选模块 | 92-94% | +2% | 聚类预分选降低分类难度 |
| +特征融合 | 93-95% | +1% | 聚类特征编码增强 |
| +联合优化 | 94-96% | +1% | 端到端训练 |

### 8.2 各测试集预期效果

| 测试集 | 难度 | Baseline | +域适应 | +预分选 | 最终目标 |
|--------|------|----------|---------|---------|----------|
| 测试集I | 简单 | ~88% | ~94% | ~96% | **>95%** |
| 测试集II | 一般 | ~82% | ~90% | ~93% | **>92%** |
| 测试集III | 复杂 | ~75% | ~85% | ~90% | **>88%** |
| **综合** | - | ~82% | ~90% | ~93% | **>92%** |

### 8.3 域适应数据增强效果分解

| 增强策略 | 解决的问题 | 预期提升 | 优先级 |
|----------|------------|----------|--------|
| **噪声注入(SNR=5dB)** | 信噪比差异 | +3-5% | ⭐⭐⭐ |
| **多信号交错** | 信号重叠 | +5-8% | ⭐⭐⭐ |
| 参数测量误差 | 测量误差 | +1-2% | ⭐⭐ |
| 信号丢失模拟 | 脉冲丢失 | +1-2% | ⭐⭐ |
| 渐进式训练 | 训练稳定性 | +1-2% | ⭐ |
| **综合域适应效果** | **域偏移** | **+10-15%** | **核心** |

### 8.4 性能指标

| 指标 | 当前值 | 目标值 |
|------|--------|--------|
| 验证准确率 | 85-90% | >92% |
| 推理时间 | ~10ms | <15ms |
| 模型大小 | ~5MB | <6MB |

---

## 九、代码文件清单

### 9.1 新增文件

```
e:\test2\2nd-EBDSC-main\
├── domain_adaptive/                   # 域适应数据增强模块 ⭐核心
│   ├── __init__.py                    # 模块初始化
│   ├── noise_injector.py              # 噪声注入（SNR=5dB）
│   ├── measurement_error.py           # 测量误差模拟
│   ├── signal_loss.py                 # 信号丢失模拟
│   ├── signal_interleaving.py         # 多信号交错模拟
│   ├── augmentor.py                   # 综合数据增强器
│   └── progressive_training.py        # 渐进式训练策略
├── precluster/
│   ├── __init__.py                    # 模块初始化
│   ├── precluster_module.py           # 预分选主模块
│   ├── adaptive_hdbscan.py            # 自适应HDBSCAN
│   ├── noise_handler.py               # 噪声处理器
│   └── cluster_confidence.py          # 聚类置信度计算
├── tcn_pos_all_precluster.py          # 两阶段训练脚本
├── models/
│   └── modern_tcn_cluster.py          # 支持聚类的ModernTCN
└── losses/
    └── two_stage_loss.py              # 两阶段损失函数
```

### 9.2 修改文件

```
e:\test2\2nd-EBDSC-main\
├── mix_data_pos_all.py                # 添加域适应数据生成函数
├── my_datastes.py                     # 添加MyDataSetWithCluster类
├── ModernTCN.py                       # 添加ModernTCNwithCluster类
└── my_tools.py                        # 添加评估工具函数
```

---

## 十、总结

### 10.1 核心问题与解决方案

**问题根源**：训练集是纯净单类信号，验证集是噪声交错信号，导致严重的域偏移问题。

**解决方案**：
1. **域适应数据增强（核心）**：让训练数据分布接近验证数据分布
   - 噪声注入（SNR=5dB）
   - 多信号交错模拟
   - 参数测量误差模拟
   - 信号丢失模拟
   - 渐进式训练策略

2. **预分选模块**：用聚类算法先分离交错信号，降低深度学习难度
   - UMAP降维 + HDBSCAN聚类
   - 自适应参数选择
   - 噪声点就近分配

3. **两阶段分类架构**：聚类预分选 + 深度学习精细分类
   - 聚类特征编码与融合
   - 两阶段联合训练

### 10.2 预期效果

| 方案 | 准确率提升 | 说明 |
|------|------------|------|
| 域适应数据增强 | +5-8% | **核心解决方案**，解决域偏移问题 |
| 预分选模块 | +2-3% | 降低分类难度 |
| 特征融合 | +1-2% | 增强特征表达 |
| **综合效果** | **+8-13%** | **从85-90%提升至92%以上** |

### 10.3 实施优先级

1. **第一优先级**：域适应数据增强（解决根本问题）
2. **第二优先级**：预分选模块（提升分类效果）
3. **第三优先级**：特征融合与联合优化（进一步优化）

### 10.4 关键成功因素

- ✅ 训练数据分布接近验证数据分布
- ✅ 聚类算法能有效分离交错信号
- ✅ 深度学习模型能利用聚类信息
- ✅ 渐进式训练保证训练稳定性
