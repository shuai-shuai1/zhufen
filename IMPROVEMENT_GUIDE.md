# 项目改进指南

> 本文档面向AI代码助手，提供具体的改进建议和实现方向。

---

## 1. 当前代码问题清单

### 1.1 高优先级问题

| 问题 | 位置 | 影响 | 改进建议 |
|:---|:---|:---|:---|
| 硬编码数据路径 | `mix_data_pos_all.py:25-30` | 可移植性差 | 使用配置文件 |
| 无命令行数据路径 | `tcn_pos_all.py` | 灵活性差 | 添加argparse参数 |
| 缺少异常处理 | 全局 | 稳定性差 | 添加try-except |
| 无日志系统 | 全局 | 难以调试 | 使用logging模块 |

### 1.2 中优先级问题

| 问题 | 位置 | 影响 | 改进建议 |
|:---|:---|:---|:---|
| 数据加载内存占用大 | `mix_data_pos_all.py` | 内存压力大 | 使用生成器/流式处理 |
| 无模型验证 | `ModernTCN.py` | 潜在bug | 添加输入维度检查 |
| 缺少类型注解 | 全局 | 可读性差 | 添加type hints |
| 无单元测试 | 全局 | 维护困难 | 添加pytest测试 |

### 1.3 低优先级问题

| 问题 | 位置 | 影响 | 改进建议 |
|:---|:---|:---|:---|
| 注释混合中英文 | 全局 | 风格不统一 | 统一注释语言 |
| 部分冗余代码 | `tcn_pos_all.py` | 代码冗余 | 清理注释掉的代码 |
| 缺少docstring | 全局 | 文档不完整 | 添加函数文档 |

---

## 2. 具体改进方案

### 2.1 配置文件改造

**创建 `config.yaml`**:

```yaml
data:
  train_dir: "2nd/训练数据集"
  valid_dir: "2nd/验证数据集"
  window_size: 1024
  num_classes: 12

model:
  name: "modernTCN"
  d_model: 128
  num_layers: 24
  large_kernel: 51
  small_kernel: 5
  ffn_ratio: 2
  dropout: 0.5

training:
  batch_size: 50
  max_epochs: 400
  learning_rate: 0.004
  hard_ratio: 0.8
  re_gen_epoch: 1
  mask_type: "random"

output:
  model_dir: "saved_models"
  log_dir: "logs"
  fig_dir: "saved_figs"
```

**创建 `config.py`**:

```python
import yaml
from dataclasses import dataclass
from typing import Optional

@dataclass
class DataConfig:
    train_dir: str = "2nd/训练数据集"
    valid_dir: str = "2nd/验证数据集"
    window_size: int = 1024
    num_classes: int = 12

@dataclass
class ModelConfig:
    name: str = "modernTCN"
    d_model: int = 128
    num_layers: int = 24
    large_kernel: int = 51
    small_kernel: int = 5
    ffn_ratio: int = 2
    dropout: float = 0.5

@dataclass
class TrainingConfig:
    batch_size: int = 50
    max_epochs: int = 400
    learning_rate: float = 0.004
    hard_ratio: float = 0.8
    re_gen_epoch: int = 1
    mask_type: str = "random"

@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        return cls(
            data=DataConfig(**cfg.get("data", {})),
            model=ModelConfig(**cfg.get("model", {})),
            training=TrainingConfig(**cfg.get("training", {})),
        )
```

### 2.2 日志系统改造

**创建 `logger.py`**:

```python
import logging
import sys
from pathlib import Path
from datetime import datetime

def setup_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    Path(log_dir).mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    file_handler = logging.FileHandler(f"{log_dir}/train_{timestamp}.log")
    file_handler.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger
```

### 2.3 数据处理优化

**改进 `mix_data_pos_all.py`**:

```python
from pathlib import Path
from typing import Iterator, Tuple
import pandas as pd

class DataLoader:
    def __init__(self, config: DataConfig):
        self.config = config
        self.train_data = None
        self.valid_data = None
    
    def load_all(self) -> Tuple[list, list]:
        """加载所有数据"""
        train_dir = Path(self.config.train_dir)
        valid_dir = Path(self.config.valid_dir)
        
        self.train_data = [
            self._read_file(f) 
            for f in sorted(train_dir.glob("*.txt"))
        ]
        self.valid_data = [
            self._read_file(f) 
            for f in sorted(valid_dir.glob("*.txt"))
        ]
        
        return self.train_data, self.valid_data
    
    def _read_file(self, path: Path) -> pd.DataFrame:
        """读取单个文件"""
        columns = ["TOA", "RF", "PW", "PA", "DOA", "TAG"]
        df = pd.read_csv(path, sep='\s+', names=columns)
        for col in columns:
            df[col] = df[col].astype(np.float32 if col != "TAG" else np.int32)
        return df
    
    def data_generator(self, df_list: list, batch_size: int) -> Iterator:
        """流式数据生成器，减少内存占用"""
        while True:
            batch = self._generate_batch(df_list, batch_size)
            yield batch
```

### 2.4 模型验证增强

**改进 `ModernTCN.py`**:

```python
class ModernTCNnew(nn.Module):
    def __init__(
        self, 
        M: int, 
        num_classes: int, 
        D: int = 128,
        large_sizes: int = 51, 
        ffn_ratio: int = 2, 
        num_layers: int = 24,
        small_size: int = 5,
        backbone_dropout: float = 0.,
        head_dropout: float = 0.,
        stem: bool = False
    ):
        super().__init__()
        
        self._validate_params(M, num_classes, D, num_layers)
        
        self.M = M
        self.num_classes = num_classes
        self.D = D
        
        if stem:
            self.stem = nn.Sequential(
                nn.Conv1d(1, D, kernel_size=1, stride=1),
                nn.BatchNorm1d(D)
            )
        
        self.stages = Stage(
            ffn_ratio, num_layers, 
            large_size=large_sizes, 
            small_size=small_size, 
            dmodel=D,
            nvars=M, 
            drop=backbone_dropout
        )
        
        self.classificationhead = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(D * M, num_classes)
        )
    
    def _validate_params(self, M, num_classes, D, num_layers):
        """验证模型参数"""
        assert M > 0, f"变量数M必须大于0, 得到 {M}"
        assert num_classes > 0, f"类别数必须大于0, 得到 {num_classes}"
        assert D > 0 and D % 8 == 0, f"嵌入维度D必须是8的倍数, 得到 {D}"
        assert num_layers > 0, f"层数必须大于0, 得到 {num_layers}"
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播
        
        Args:
            x: 输入张量
               - 如果stem=True: [B, L, M]
               - 如果stem=False: [B, L, M, D]
        
        Returns:
            输出张量 [B, L, num_classes]
        """
        B, L = x.shape[:2]
        
        if hasattr(self, 'stem'):
            assert x.dim() == 3, f"期望3D输入 [B, L, M], 得到 {x.dim()}D"
            assert x.shape[2] == self.M, f"期望M={self.M}, 得到 {x.shape[2]}"
        else:
            assert x.dim() == 4, f"期望4D输入 [B, L, M, D], 得到 {x.dim()}D"
            assert x.shape[2] == self.M, f"期望M={self.M}, 得到 {x.shape[2]}"
            assert x.shape[3] == self.D, f"期望D={self.D}, 得到 {x.shape[3]}"
        
        return self._forward_impl(x)
```

### 2.5 训练流程重构

**创建 `trainer.py`**:

```python
from typing import Dict, Optional
from pathlib import Path
import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        config: TrainingConfig,
        device: torch.device,
        logger: logging.Logger
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.logger = logger
        self.scaler = GradScaler()
        
        self.best_loss = float('inf')
        self.history = {"train_loss": [], "val_loss": [], "accuracy": []}
    
    def train_epoch(self, train_loader) -> float:
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            with autocast():
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        for inputs, targets in val_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            total_loss += loss.item()
            all_preds.append(outputs.argmax(dim=-1).cpu())
            all_targets.append(targets.cpu())
        
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        return {
            "loss": total_loss / len(val_loader),
            "accuracy": accuracy_score(all_targets, all_preds),
            "precision": precision_score(all_targets, all_preds, average='weighted'),
            "recall": recall_score(all_targets, all_preds, average='weighted')
        }
    
    def save_checkpoint(self, path: str, is_best: bool = False):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
            "best_loss": self.best_loss
        }
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = Path(path).parent / "best_model.pth"
            torch.save(checkpoint, best_path)
    
    def criterion(self, outputs, targets):
        return nn.CrossEntropyLoss()(outputs.view(-1, 12), targets.view(-1))
```

---

## 3. 模型改进方向

### 3.1 注意力增强

```python
class AttentionEnhancedBlock(nn.Module):
    """带局部注意力的TCN Block"""
    
    def __init__(self, d_model, num_heads=4, window_size=64):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads)
        self.local_window = window_size
    
    def forward(self, x):
        B, M, D, N = x.shape
        
        # 局部注意力
        x_flat = x.reshape(B * M, D, N).permute(2, 0, 1)
        
        # 创建局部注意力mask
        mask = torch.zeros(N, N)
        for i in range(N):
            start = max(0, i - self.local_window // 2)
            end = min(N, i + self.local_window // 2 + 1)
            mask[i, start:end] = 1
        
        attn_out, _ = self.attention(x_flat, x_flat, x_flat, attn_mask=mask)
        
        return x + attn_out.permute(1, 2, 0).reshape(B, M, D, N)
```

### 3.2 对比学习头

```python
class ContrastiveHead(nn.Module):
    """对比学习投影头"""
    
    def __init__(self, d_model, proj_dim=64):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, proj_dim)
        )
    
    def forward(self, x):
        # x: [B, M, D, N]
        features = x.mean(dim=[1, 3])  # [B, D]
        projections = self.projector(features)
        return F.normalize(projections, dim=-1)

def contrastive_loss(z1, z2, temperature=0.1):
    """对比损失"""
    batch_size = z1.shape[0]
    
    # 正样本对
    pos_sim = (z1 * z2).sum(dim=-1) / temperature
    
    # 负样本对
    neg_sim = torch.mm(z1, z2.t()) / temperature
    
    # InfoNCE损失
    labels = torch.arange(batch_size, device=z1.device)
    loss = F.cross_entropy(neg_sim, labels)
    
    return loss
```

### 3.3 多任务学习

```python
class MultiTaskHead(nn.Module):
    """多任务输出头"""
    
    def __init__(self, d_model, num_classes=12):
        super().__init__()
        self.classifier = nn.Linear(d_model, num_classes)
        self.quality_regressor = nn.Linear(d_model, 1)
        self.unknown_detector = nn.Linear(d_model, 2)
    
    def forward(self, x):
        # x: [B, N, D]
        class_out = self.classifier(x)
        quality_out = self.quality_regressor(x).squeeze(-1)
        unknown_out = self.unknown_detector(x)
        
        return {
            "classification": class_out,
            "quality": quality_out,
            "unknown": unknown_out
        }
```

---

## 4. 数据增强扩展

### 4.1 真实噪声模拟

```python
class RealisticNoise:
    """真实噪声模拟"""
    
    @staticmethod
    def add_measurement_noise(df, snr_db=20):
        """添加测量噪声"""
        for col in ['RF', 'PW', 'PA', 'DOA']:
            signal_power = df[col].std() ** 2
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = np.random.normal(0, np.sqrt(noise_power), len(df))
            df[col] += noise
        return df
    
    @staticmethod
    def add_multipath_effect(df, probability=0.1):
        """模拟多径效应"""
        mask = np.random.random(len(df)) < probability
        df.loc[mask, 'PA'] -= np.random.choice([3, 6, 10], mask.sum())
        return df
    
    @staticmethod
    def add_pulse_dropping(df, drop_rate=0.05):
        """模拟脉冲丢失"""
        keep_mask = np.random.random(len(df)) > drop_rate
        return df[keep_mask].reset_index(drop=True)
    
    @staticmethod
    def add_time_jitter(df, jitter_std=1e-6):
        """模拟时间抖动"""
        df['TOA'] += np.random.normal(0, jitter_std, len(df))
        return df.sort_values('TOA').reset_index(drop=True)
```

### 4.2 Mixup增强

```python
def mixup_data(x1, y1, x2, y2, alpha=0.2):
    """Mixup数据增强"""
    lam = np.random.beta(alpha, alpha)
    
    x_mixed = lam * x1 + (1 - lam) * x2
    y_mixed = lam * y1 + (1 - lam) * y2
    
    return x_mixed, y_mixed
```

---

## 5. 性能优化建议

### 5.1 使用torch.compile (PyTorch 2.0+)

```python
model = ModernTCNnew(...)
model = torch.compile(model, mode="reduce-overhead")
```

### 5.2 分布式训练

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

model = DDP(model, device_ids=[local_rank])
```

### 5.3 梯度累积

```python
accumulation_steps = 4

for i, (inputs, targets) in enumerate(train_loader):
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets) / accumulation_steps
    
    scaler.scale(loss).backward()
    
    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

---

## 6. 测试用例

### 6.1 单元测试示例

```python
import pytest
import torch

class TestModernTCN:
    @pytest.fixture
    def model(self):
        return ModernTCNnew(M=5, num_classes=12, D=128, num_layers=2)
    
    def test_forward_shape_with_wve(self, model):
        x = torch.randn(2, 1024, 5, 128)
        out = model(x)
        assert out.shape == (2, 1024, 12)
    
    def test_forward_shape_with_stem(self):
        model = ModernTCNnew(M=5, num_classes=12, D=128, num_layers=2, stem=True)
        x = torch.randn(2, 1024, 5)
        out = model(x)
        assert out.shape == (2, 1024, 12)
    
    def test_invalid_input_shape(self, model):
        x = torch.randn(2, 1024, 5)  # 缺少嵌入维度
        with pytest.raises(AssertionError):
            model(x)

class TestWideValueEmbedding:
    @pytest.fixture
    def dataset(self):
        inputs = torch.randn(10, 1024, 5)
        targets = torch.randint(0, 12, (10, 1024))
        return MyDataSet(inputs, targets, hard=0.8)
    
    def test_embedding_shape(self, dataset):
        pe, target = dataset[0]
        assert pe.shape == (1024, 5, 128)
        assert target.shape == (1024,)
    
    def test_masking_applied(self, dataset):
        dataset.hard = 1.0
        pe1, _ = dataset[0]
        pe2, _ = dataset[0]
        # 掩码是随机的，两次结果应该不同
        assert not torch.allclose(pe1, pe2)
```

---

## 7. 改进优先级建议

```
第一阶段 (立即改进):
├── 1. 添加配置文件系统
├── 2. 添加日志系统
└── 3. 添加异常处理

第二阶段 (短期改进):
├── 1. 重构训练流程
├── 2. 添加模型验证
└── 3. 添加单元测试

第三阶段 (中期改进):
├── 1. 实现注意力增强
├── 2. 添加对比学习
└── 3. 扩展数据增强

第四阶段 (长期改进):
├── 1. 多任务学习
├── 2. 分布式训练
└── 3. 模型压缩
```

---

*文档版本: 1.0*
