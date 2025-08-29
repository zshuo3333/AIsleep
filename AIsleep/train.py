import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from net1d import Net1DWithAttention  # 修改导入模型的模块
import warnings
from data_utils import NPZDataset, get_dataloader  # 确保正确导入
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

warnings.filterwarnings('ignore')

# 初始化分布式模式
def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ['RANK'])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.gpu = int(os.environ['LOCAL_RANK'])
    else:
        print('Not using distributed mode')
        args.rank = 0
        args.world_size = 1
        args.gpu = 0
        return

    torch.cuda.set_device(args.gpu)
    dist.init_process_group(backend='nccl', init_method='env://', world_size=args.world_size, rank=args.rank)
    dist.barrier()
    args.distributed = True

# 设置设备和随机种子
def setup(args):
    device = torch.device(f'cuda:{args.gpu}')
    seed = 666 + args.rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    return device

# GPU上进行数据增强
def simple_augment_gpu(x):
    noise = torch.randn_like(x, device=x.device) * 0.01  # 调整噪声水平
    return x + noise

def get_model(device, args):
    model = Net1DWithAttention(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 3, 3, 4, 4, 5, 5],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=True,
        use_do=True,
        n_classes=5,
    ).to(device)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[args.gpu], find_unused_parameters=True)
    return model

def train_model(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    for inputs, freq_features, labels in train_loader:
        inputs, freq_features, labels = inputs.to(device, non_blocking=True), freq_features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        
        # 在 GPU 上执行数据增强
        inputs = simple_augment_gpu(inputs)

        optimizer.zero_grad()
        outputs = model(inputs, freq_features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # 清除不再使用的变量，避免内存泄漏
        del inputs, freq_features, labels, outputs, loss
        torch.cuda.empty_cache()

    return running_loss / len(train_loader)

def validate_model(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for inputs, freq_features, labels in val_loader:
            inputs, freq_features, labels = inputs.to(device, non_blocking=True), freq_features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(inputs, freq_features)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            
            # 清除不再使用的变量，避免内存泄漏
            del inputs, freq_features, labels, outputs, loss
            torch.cuda.empty_cache()

    return running_loss / len(val_loader)

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.best_score = None
        self.epochs_no_improve = 0
        self.early_stop = False

    def __call__(self, val_loss):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.delta:
            self.epochs_no_improve += 1
            if self.epochs_no_improve >= self.patience:
                if self.verbose:
                    print("Early stopping")
                self.early_stop = True
        else:
            self.best_score = score
            self.epochs_no_improve = 0

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', default='/home/xiedonglin/sleepstage_v2/data_paths/20241019/all_3000_seed666/train_paths.txt', type=str, help='Path to the training directory')
    parser.add_argument('--val_dir', default='/home/xiedonglin/sleepstage_v2/data_paths/20241019/all_3000_seed666/val_paths.txt', type=str, help='Path to the validation directory')
    parser.add_argument('--model_save_dir', default='/data1/1shared/xiedonglin/sleep_models_v2/20241019/all_666_final.pth', type=str, help='Path to save the final model')
    parser.add_argument('--best_model_save_dir', default='/data1/1shared/xiedonglin/sleep_models_v2/20241019/all_666_best.pth', type=str, help='Path to save the best model')
    parser.add_argument('--batch_size', default=256, type=int, help='Batch size for training')
    parser.add_argument('--num_epochs', default=50, type=int, help='Number of epochs for training')
    parser.add_argument('--patience', default=4, type=int, help='Patience for early stopping')
    args = parser.parse_args()

    init_distributed_mode(args)
    device = setup(args)
    
    # 使用分布式加载器
    train_loader = get_dataloader(args.train_dir, args.batch_size, shuffle=True, pin_memory=True, num_workers=4, distributed=args.distributed)
    val_loader = get_dataloader(args.val_dir, args.batch_size, shuffle=False, pin_memory=True, num_workers=4, distributed=args.distributed)
    
    model = get_model(device, args)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.3, mode='min')

    best_val_loss = float('inf')
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)

    for epoch in tqdm(range(args.num_epochs), desc="Epochs"):
        train_loss = train_model(model, train_loader, criterion, optimizer, device, epoch)
        val_loss = validate_model(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        if args.rank == 0:  # Only rank 0 process should save the model and print the loss
            print(f'Epoch {epoch+1}, Train Loss: {train_loss}, Val Loss: {val_loss}')
            
            # 保存验证集 loss 最低的最优模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_model(model.module, args.best_model_save_dir)
            
        early_stopping(val_loss)
        if early_stopping.early_stop:
            if args.rank == 0:
                print("Early stopping triggered")
            break

    if args.rank == 0:
        # 最后保存最终的模型
        save_model(model.module, args.model_save_dir)
        print("Training completed. Final model saved.")

if __name__ == '__main__':
    main()

