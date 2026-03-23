import torch
import torch.utils.data as Data
import numpy as np
import torch.nn.functional as F


class MyDataSet(Data.Dataset):
    """自定义数据集函数"""

    def __init__(self, inputs, targets, hard=None, pos_d=128, if_emb=True, f_mask=lambda x: torch.rand_like(x) * 2 - 1):
        super(MyDataSet, self).__init__()
        self.inputs = inputs
        self.targets = targets
        
        if not if_emb:
            return
        
        self.d_model = pos_d
        self.d_step = 8
        # mod_max = 65536 = 2**N 因为满足 2 ** (N*d_step/d_model) == 2
        mod_max = 65536
        # div_term
        # self.div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)).to(device)
        # self.div_term = (1. / (65536 ** (torch.arange(0, d_model, 2) / d_model))).to(device)
        self.div_term = (
            1. / (mod_max ** (torch.arange(0, self.d_model, self.d_step) / self.d_model)))
        # mod_d = lambda d: mod_max ** (np.floor(d/d_step)*d_step / d_model)
        # 根据 mod 查维度，上界 <
        self.d_mod = lambda m: np.floor(
            self.d_step * np.log2(m)).astype(np.int64) + 1
        self.hard = hard

        # def f_mask(x): return torch.mean(x, axis=0)
        # f_mask = lambda x: torch.rand_like(x) * 2 - 1
        # f_mask = lambda x: torch.zeros_like(x)
        self.f_mask = f_mask
        
    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        
        if not hasattr(self, 'd_model'):
            inputs = self.inputs[idx]
            # 除第一个维度，每一个维度正则化
            inputs = (inputs - inputs.mean(axis=0)) / inputs.std(axis=0)
            inputs[:, 0] = ( self.inputs[idx][:, 0] / 5e5  - 0.0002) / 0.0005
            # inputs = self.inputs[idx] / 65536 # old use
            # inputs = self.inputs[idx]
            # # !!! input[:, 0] = label
            # inputs[:, 0] = self.targets[idx][:, 0]
            return inputs, self.targets[idx]

        # * POS [1024, 5] -> [1024, 5, 128]
        positions: torch.FloatTensor = self.inputs[idx]  # [1024, 5]
        win_size, input_channels = positions.size()
        pe = torch.zeros(win_size, input_channels, self.d_model)

        positions = positions.unsqueeze(-1)  # [1024, 5, 1]

        # pe[:, :, 0::2] = torch.sin(positions * self.div_term * torch.pi)
        # pe[:, :, 1::2] = torch.cos(positions * self.div_term * torch.pi)

        for i in range(self.d_step):
            pe[:, :, i::self.d_step] = (
                positions * self.div_term + 1 / self.d_step * i) % 1 * 2 - 1
            # # linearV
            # pe[:, :, i::self.d_step] = torch.absolute((positions * self.div_term + 1 / self.d_step * i) % 1 - 0.5) * 2 - 1

        if self.hard:

            if np.random.rand() < 1 * self.hard:
                # 1 RF mimax in 5 ~ 28
                mask_d_min = np.random.randint(self.d_mod(5), self.d_mod(60))
                pe[:, 1, mask_d_min:] = self.f_mask(pe[:, 1, mask_d_min:])

            if np.random.rand() < 1 * self.hard:
                # 2 PW * 10 mimax in 6 ~ 50
                mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(100))
                pe[:, 2, mask_d_min:] = self.f_mask(pe[:, 2, mask_d_min:])

            if np.random.rand() < 0.1 * self.hard:
                # 3 RF ?
                pe[:, 3, :] = self.f_mask(pe[:, 3, :])

            if np.random.rand() < 0.5 * self.hard:
                # 4 DOA mimax in 6 ~ 7
                mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(14))
                pe[:, 4, mask_d_min:] = self.f_mask(pe[:, 4, mask_d_min:])

        return pe, self.targets[idx]


class MyDataSet_woEmb(MyDataSet):
    """自定义数据集函数"""

    def __init__(self, inputs, targets, hard=None, pos_d=128, f_mask=None):
        super(MyDataSet_woEmb, self).__init__(inputs, targets, hard, pos_d, False)


class MyDataSetWithCluster(MyDataSet):
    """包含聚类特征的增强数据集。"""

    def __init__(
        self,
        inputs,
        targets,
        cluster_labels=None,
        cluster_confidence=None,
        hard=None,
        pos_d=128,
        if_emb=True,
        f_mask=lambda x: torch.rand_like(x) * 2 - 1,
        target_clusters: int = 12,
    ):
        super(MyDataSetWithCluster, self).__init__(
            inputs=inputs,
            targets=targets,
            hard=hard,
            pos_d=pos_d,
            if_emb=if_emb,
            f_mask=f_mask,
        )
        self.target_clusters = int(target_clusters)
        self.cluster_labels = None if cluster_labels is None else torch.as_tensor(cluster_labels, dtype=torch.long)
        self.cluster_confidence = None if cluster_confidence is None else torch.as_tensor(cluster_confidence, dtype=torch.float32)

    def _encode_cluster_feature(self, labels: torch.Tensor, confidence: torch.Tensor | None) -> torch.Tensor:
        labels = labels.view(-1).clone()
        labels = torch.clamp(labels, min=0, max=self.target_clusters - 1)
        onehot = F.one_hot(labels, num_classes=self.target_clusters).float()
        if confidence is None:
            confidence = torch.ones(labels.shape[0], dtype=torch.float32)
        confidence = torch.clamp(confidence.view(-1).float(), 0.0, 1.0)
        weighted = onehot * confidence.unsqueeze(-1)
        return torch.cat([weighted, confidence.unsqueeze(-1)], dim=-1)

    def __getitem__(self, idx):
        pe, target = super(MyDataSetWithCluster, self).__getitem__(idx)
        if self.cluster_labels is None:
            return pe, target
        labels = self.cluster_labels[idx]
        confidence = None if self.cluster_confidence is None else self.cluster_confidence[idx]
        cluster_feature = self._encode_cluster_feature(labels, confidence)
        return pe, target, cluster_feature
