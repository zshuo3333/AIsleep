'''
一次性加载
'''
# import torch
# from torch.utils.data import Dataset
# import numpy as np
# from torch.utils.data import DataLoader

# class NPZDataset(Dataset):
#     def __init__(self, file_paths):
#         self.file_paths = file_paths
#         self.samples = []

#         for file_path in self.file_paths:
#             data = np.load(file_path)
#             signals = data['x']  # 信号数据，形状 (98, 1, 3000)
#             labels = data['y']  # 标签数据，形状 (98,)
#             freq_features = data['freq_features']  # 频域特征，形状 (98, 1, 39)
#             for signal, label, freq_feature in zip(signals, labels, freq_features):
#                 self.samples.append((signal, freq_feature, label))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         signal, freq_feature, label = self.samples[idx]
#         signal = torch.from_numpy(signal).float()  # 确保信号数据是 float 类型
#         freq_feature = torch.from_numpy(freq_feature).float()  # 确保频域特征数据是 float 类型
#         label = torch.tensor(label, dtype=torch.long)  # 标签数据转换为长整型

#         return signal, freq_feature, label

# def get_data_loader(file_paths, batch_size=32, shuffle=True):
#     dataset = NPZDataset(file_paths)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)




'''
按需加载
'''
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# 加载文件路径的函数
def load_paths_from_file(filename):
    with open(filename, 'r') as file:
        paths = file.read().splitlines()  # 每行是一个文件路径
    return paths

class NPZDataset(Dataset):
    def __init__(self, file_paths):
        self.samples = []
        for file_path in file_paths:
            data = np.load(file_path)
            num_samples = len(data['x'])  # 获取文件中的样本数量
            for idx in range(num_samples):
                self.samples.append((file_path, idx))  # 保存文件路径和样本索引

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, sample_idx = self.samples[idx]
        data = np.load(file_path)  # 在需要时按需加载数据
        signal = data['x'][sample_idx]  # 按样本索引加载信号数据
        freq_feature = data['freq_features'][sample_idx]  # 加载频域特征
        label = data['y'][sample_idx]  # 加载标签

        # 转换为 PyTorch Tensor
        signal = torch.from_numpy(signal).float()  
        freq_feature = torch.from_numpy(freq_feature).float()  
        label = torch.tensor(label, dtype=torch.long)  

        return signal, freq_feature, label

def get_dataloader(paths_file, batch_size, shuffle=True, pin_memory=False, num_workers=2, distributed=False):
    paths = load_paths_from_file(paths_file)  # 从文件中读取路径
    dataset = NPZDataset(paths)
    if distributed:
        sampler = torch.utils.data.distributed.DistributedSampler(dataset)
    else:
        sampler = None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None and shuffle), drop_last=True, num_workers=num_workers, pin_memory=pin_memory, sampler=sampler)
    return loader

