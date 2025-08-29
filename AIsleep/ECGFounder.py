import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from net1d import Net1D  # 你已有的Net1D

# ================= 数据集 ================= #
class ECGDataset(Dataset):
    def __init__(self, data_dir):
        self.file_list = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".npz")]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])
        signal = data["signal"].astype(np.float32)
        label = int(data["y"])
        feature = data["feature"].astype(np.float32)  # 假设你保存的临床特征是 "feature"
        
        signal = np.expand_dims(signal, axis=0)  # [1, length]
        return torch.tensor(signal), torch.tensor(feature), torch.tensor(label)

# ================= 基础ECG模型加载 ================= #
def ft_1lead_ECGFounder(device, pth, n_classes, return_feature=True):
    model = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        return_features=return_feature,
        n_classes=n_classes
    )

    checkpoint = torch.load(pth, map_location=device,weights_only=False)
    state_dict = checkpoint["state_dict"]
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("dense.")}
    model.load_state_dict(state_dict, strict=False)

    # 替换 dense，使其不会影响我们提取特征
    model.dense = nn.Linear(model.dense.in_features, n_classes).to(device)
    
    # 冻结原模型
    for param in model.parameters():
        param.requires_grad = False
    
    return model.to(device)

# ================= 融合模型 ================= #
class FusionModel(nn.Module):
    def __init__(self, ecg_model, feature_dim, n_classes):
        super(FusionModel, self).__init__()
        self.ecg_model = ecg_model  # 不训练
        self.mlp = nn.Sequential(
            nn.Linear(1024 + feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, n_classes)
        )

    def forward(self, x, feat):
        with torch.no_grad():
            _, ecg_feat = self.ecg_model(x)  # 只取ECG的1024特征
        combined = torch.cat([ecg_feat, feat], dim=1)
        return self.mlp(combined)

# ================= 训练函数 ================= #
def train(model, loader, device, epochs=10, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.mlp.parameters(), lr=lr)  # 只训练MLP

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        preds, labels = [], []
        for signals, feats, y in tqdm(loader):
            signals, feats, y = signals.to(device), feats.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(signals, feats)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds.extend(torch.argmax(logits, 1).cpu().numpy())
            labels.extend(y.cpu().numpy())

        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds)
        print(f"Epoch {epoch+1}: Loss={total_loss/len(loader):.4f}, Acc={acc:.4f}, F1={f1:.4f}")


# ================= 主程序 ================= #
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = "your_dataset_path"
    dataset = ECGDataset(data_dir)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # 加载ECG模型
    ecg_model = ft_1lead_ECGFounder(device, "AIsleep/checkpoint/1_lead_ECGFounder.pth", n_classes=2)

    # 取一条数据看临床特征维度
    _, feat, _ = dataset[0]
    feature_dim = feat.shape[0]

    # 融合模型
    fusion_model = FusionModel(ecg_model, feature_dim=feature_dim, n_classes=2).to(device)

    # 训练
    train(fusion_model, loader, device, epochs=5)
