# import numpy as np
# import pandas as pd
# import os
# from sklearn.model_selection import train_test_split
# import torch
# from torch.utils.data import Dataset,DataLoader
# from xgboost import XGBClassifier
# from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
# class model:
#     def __init__(self, model_path_ECG,model_path_feature):
#         self.model_feature=XGBClassifier(booster='gblinear',
#                                          learning_rate=0.05,
#                                          n_estimators=200,
#                                          max_depth=6,
#                                          min_child_weight=1,
#                                          gamma=0,
#                                          subsample=0.8,
#                                          colsample_bytree=0.8,
#                                          )
#         if model_path_ECG is not None:
#             self.model_ECG.load_model(model_path_ECG)
#         self.model_ECG=XGBClassifier(booster='gblinear',
#                                          learning_rate=0.01,
#                                          n_estimators=100,
#                                          max_depth=6,
#                                          min_child_weight=1,
#                                          gamma=0,
#                                          subsample=0.8,
#                                          colsample_bytree=0.8,
#                                          )
#         if model_path_feature is not None:
#             self.model_feature.load_model(model_path_feature)
# class Dataset_feature(Dataset):
#     def __init__(self, data):
#         # 接收划分后的DataFrame，而非文件路径
#         self.labels = data['cfs-osa']
#         selected_features = [
#             'nsrr_age','cfs_sex','nsrr_bmi'
#         ]
#         self.data = data[selected_features]
    
#     def __len__(self):
#         return len(self.data)
    
#     def __getitem__(self, idx):
#         features = self.data.iloc[idx].values.astype(float)
#         label = self.labels.iloc[idx]
#         return torch.tensor(features, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# class Dataset_ECG(Dataset):
#     def __init__(self, data):
#         # 接收划分后的DataFrame，而非文件路径
#         self.labels = data['cfs-osa']
#         selected_features = [
#             "HRVIndex_NN_20", "HRVIndex_PNN_20",
#             "HRVIndex_SampEn", "HRVIndex_NN_50", "HRVIndex_ApEn", "HRVIndex_PNN_50",
#             "HRVIndex_TriangularIndex", "cfs_smoker", "HRVIndex_RMSSD", "HealthIndex_HRV",
#             "HealthIndex_Fatigue",  "HRVIndex_DFA"
#         ]
#         self.data = data[selected_features]
    
#     def __len__(self):
#         return len(self.data)
    
#     def __getitem__(self, idx):
#         features = self.data.iloc[idx].values.astype(float)
#         label = self.labels.iloc[idx]
#         return torch.tensor(features, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
# def load_split_data(ecg_path,feature_path,test_size=0.2,random_state=42):
#     ecg_data=pd.read_csv(ecg_path)
#     feature_data=pd.read_csv(feature_path)
#     train_ecg,test_ecg=train_test_split(ecg_data,test_size=test_size,random_state=random_state)
#     train_feature,test_feature=train_test_split(feature_data,test_size=test_size,random_state=random_state)
#     train_dataset_ecg = Dataset_ECG(train_ecg)
#     test_dataset_ecg = Dataset_ECG(test_ecg)
#     train_dataset_feature = Dataset_feature(train_feature)
#     test_dataset_feature = Dataset_feature(test_feature)
    
#     # 创建数据加载器
#     train_loader_ecg = DataLoader(train_dataset_ecg, batch_size=128, shuffle=True, num_workers=4)
#     test_loader_ecg = DataLoader(test_dataset_ecg, batch_size=128, shuffle=False, num_workers=4)
#     train_loader_feature = DataLoader(train_dataset_feature, batch_size=128, shuffle=True, num_workers=4)
#     test_loader_feature = DataLoader(test_dataset_feature, batch_size=128, shuffle=False, num_workers=4)
    
#     return (train_loader_ecg, test_loader_ecg,
#             train_loader_feature, test_loader_feature)
# def dataloader_to_numpy(dataloader):
#     """
#     将 PyTorch DataLoader 转换为 NumPy 数组（特征和标签）
#     返回: X (特征矩阵), y (标签数组)
#     """
#     all_features = []
#     all_labels = []
    
#     # 遍历 DataLoader 中的所有批次
#     for features, labels in dataloader:
#         # 1. 转换为 NumPy 数组（XGBoost 不直接支持 PyTorch 张量）
#         if isinstance(features, torch.Tensor):
#             features = features.numpy()  # 张量转 NumPy
#         if isinstance(labels, torch.Tensor):
#             labels = labels.numpy().flatten()  # 确保标签是一维数组
        
#         # 2. 收集所有批次数据
#         all_features.append(features)
#         all_labels.append(labels)
    
#     # 3. 合并所有批次为完整数据
#     X = np.vstack(all_features)  # 垂直堆叠特征（形状：[总样本数, 特征数]）
#     y = np.hstack(all_labels)    # 水平堆叠标签（形状：[总样本数]）
    
#     return X, y
# if __name__ == "__main__":
#     model=model(None,None)
# #先训练
#     train_loader_ecg, test_loader_ecg,train_loader_feature, test_loader_feature=load_split_data(r'AIsleep\data\merged_feature.csv',r'AIsleep\data\merged_feature.csv')
#     X,y=dataloader_to_numpy(train_loader_feature)

#     model.model_feature.fit(X,y)
#     model.model_feature.save_model(r'AIsleep\model\model_feature.json')
#     X,y=dataloader_to_numpy(test_loader_feature)
#     predictions=model.model_feature.predict(X)
#     print("使用临床特征进行预测指标：")
#     print(accuracy_score(y,predictions))
#     print(classification_report(y,predictions))
#     print(confusion_matrix(y,predictions))
#     X,y=dataloader_to_numpy(train_loader_ecg)
#     model.model_ECG.fit(X,y)
#     model.model_ECG.save_model(r'AIsleep\model\model_ecg.json')
#     X,y=dataloader_to_numpy(test_loader_ecg)

#     predictions=model.model_ECG.predict(X)
#     print("使用ECG特征进行预测指标：")
#     print(accuracy_score(y,predictions))
#     print(classification_report(y,predictions))
#     print(confusion_matrix(y,predictions))
#     # model.model_feature.fit(train_loader_feature)
#     # model.model_feature.save_model(r'AIsleep\model\model_feature.json')
#     # predictions=model.model_feature.predict(test_loader_feature)
#     # print(accuracy_score(test_loader_feature.labels,predictions))
#     # print(classification_report(test_loader_feature.labels,predictions))    
#     # print(f"ECG训练集批次数量: {len(train_loader_ecg)}")
#     # print(f"ECG测试集批次数量: {len(test_loader_ecg)}")
#     # print(f"特征训练集批次数量: {len(train_loader_feature)}")
#     # print(f"特征测试集批次数量: {len(test_loader_feature)}")


import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
import numpy as np
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

# ========== 定义 bootstrap 置信区间函数 ==========
def bootstrap_ci(y_true, y_pred, y_prob, metrics, n_bootstraps=1000, ci=95, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    results = {name: [] for name in metrics}
    
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, n)  # bootstrap 重采样
        y_true_bs, y_pred_bs, y_prob_bs = y_true[idx], y_pred[idx], y_prob[idx]
        
        for name, func in metrics.items():
            if name == "AUC":
                results[name].append(func(y_true_bs, y_prob_bs))
            elif name == "Specificity":
                # 特异度 = TN / (TN+FP)
                tn, fp, fn, tp = confusion_matrix(y_true_bs, y_pred_bs).ravel()
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0
                results[name].append(spec)
            else:
                results[name].append(func(y_true_bs, y_pred_bs))
    
    ci_results = {}
    for name, values in results.items():
        mean = np.mean(values)
        lower = np.percentile(values, (100 - ci) / 2)
        upper = np.percentile(values, 100 - (100 - ci) / 2)
        ci_results[name] = (mean, (lower, upper))
    
    return ci_results


# ========== 定义指标集合 ==========
metrics = {
    "Accuracy": accuracy_score,
    "Recall": recall_score,
    "Specificity": None,  # 单独算
    "F1": f1_score,
    "AUC": roc_auc_score
}

# ==================== 模型类 ==================== #
class Model:
    def __init__(self, model_path_ECG=None, model_path_feature=None):
        self.model_feature = None
        self.model_ECG = None

        if model_path_feature is not None and os.path.exists(model_path_feature):
            self.model_feature = XGBClassifier()
            self.model_feature.load_model(model_path_feature)

        if model_path_ECG is not None and os.path.exists(model_path_ECG):
            self.model_ECG = XGBClassifier()
            self.model_ECG.load_model(model_path_ECG)

# ==================== 数据集 ==================== #
class Dataset_feature(Dataset):
    def __init__(self, data):
        self.labels = data["cfs-osa"]
        selected_features = ["nsrr_age", "cfs_sex", "nsrr_bmi"]
        self.data = data[selected_features]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features = self.data.iloc[idx].values.astype(float)
        label = self.labels.iloc[idx]
        return torch.tensor(features, dtype=torch.float32), torch.tensor(
            label, dtype=torch.long
        )


class Dataset_ECG(Dataset):
    def __init__(self, data):
        self.labels = data["cfs-osa"]
        selected_features = [
            "HRVIndex_NN_20",
            "HRVIndex_PNN_20",
            "HRVIndex_SampEn",
            "HRVIndex_NN_50",
            "HRVIndex_ApEn",
            "HRVIndex_PNN_50",
            "HRVIndex_TriangularIndex",
            "cfs_smoker",
            "HRVIndex_RMSSD",
            "HealthIndex_HRV",
            "HealthIndex_Fatigue",
            "HRVIndex_DFA",
        ]
        self.data = data[selected_features]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features = self.data.iloc[idx].values.astype(float)
        label = self.labels.iloc[idx]
        return torch.tensor(features, dtype=torch.float32), torch.tensor(
            label, dtype=torch.long
        )


# ==================== 数据处理 ==================== #
def load_split_data(ecg_path, feature_path, test_size=0.3, random_state=42):
    ecg_data = pd.read_csv(ecg_path)
    feature_data = pd.read_csv(feature_path)

    train_ecg, test_ecg = train_test_split(
        ecg_data, test_size=test_size, random_state=random_state
    )
    train_feature, test_feature = train_test_split(
        feature_data, test_size=test_size, random_state=random_state
    )

    train_dataset_ecg = Dataset_ECG(train_ecg)
    test_dataset_ecg = Dataset_ECG(test_ecg)
    train_dataset_feature = Dataset_feature(train_feature)
    test_dataset_feature = Dataset_feature(test_feature)

    train_loader_ecg = DataLoader(
        train_dataset_ecg, batch_size=128, shuffle=True, num_workers=4
    )
    test_loader_ecg = DataLoader(
        test_dataset_ecg, batch_size=128, shuffle=False, num_workers=4
    )
    train_loader_feature = DataLoader(
        train_dataset_feature, batch_size=128, shuffle=True, num_workers=4
    )
    test_loader_feature = DataLoader(
        test_dataset_feature, batch_size=128, shuffle=False, num_workers=4
    )

    return (
        train_loader_ecg,
        test_loader_ecg,
        train_loader_feature,
        test_loader_feature,
    )


def dataloader_to_numpy(dataloader):
    all_features = []
    all_labels = []
    for features, labels in dataloader:
        if isinstance(features, torch.Tensor):
            features = features.numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.numpy().flatten()
        all_features.append(features)
        all_labels.append(labels)

    X = np.vstack(all_features)
    y = np.hstack(all_labels)
    return X, y


# ==================== 智能调参函数 ==================== #
def tune_xgb(X, y, cv=3, n_iter=20, random_state=42):
    param_dist = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 4, 5, 6, 8, 10],
        "learning_rate": [0.001, 0.01, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "gamma": [0, 0.1, 0.2, 0.5],
        "min_child_weight": [1, 3, 5, 7],
    }

    xgb = XGBClassifier(booster="gblinear", random_state=random_state, n_jobs=-1)
    search = RandomizedSearchCV(
        estimator=xgb,
        param_distributions=param_dist,
        scoring="accuracy",
        n_iter=n_iter,
        cv=cv,
        verbose=2,
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X, y)
    print("最佳参数:", search.best_params_)
    print("最佳得分:", search.best_score_)
    return search.best_estimator_


# ==================== 主程序 ==================== #
if __name__ == "__main__":
    model = Model(None, None)

    # 加载数据
    train_loader_ecg, test_loader_ecg, train_loader_feature, test_loader_feature = load_split_data(
        r"AIsleep\data\merged_feature.csv", r"AIsleep\data\merged_feature.csv"
    )

    # ========== 临床特征模型 ========== #
    X_train, y_train = dataloader_to_numpy(train_loader_feature)
    best_feature_model = tune_xgb(X_train, y_train)
    model.model_feature = best_feature_model
    model.model_feature.save_model(r"AIsleep\model\model_feature.json")

    X_test, y_test = dataloader_to_numpy(test_loader_feature)
    preds_feature = model.model_feature.predict(X_test)
    probs_feature = model.model_feature.predict_proba(X_test)[:, 1]
    print("\n使用临床特征进行预测指标：")
    print("Accuracy:", accuracy_score(y_test, preds_feature))
    print("ROC-AUC:", roc_auc_score(y_test, probs_feature))
    print(classification_report(y_test, preds_feature))
    print(confusion_matrix(y_test, preds_feature))

    # ========== ECG特征模型 ========== #
    X_train, y_train = dataloader_to_numpy(train_loader_ecg)
    best_ecg_model = tune_xgb(X_train, y_train)
    model.model_ECG = best_ecg_model
    model.model_ECG.save_model(r"AIsleep\model\model_ecg.json")

    X_test, y_test = dataloader_to_numpy(test_loader_ecg)
    preds = model.model_ECG.predict(X_test)
    probs = model.model_ECG.predict_proba(X_test)[:, 1]
    print("\n使用ECG特征进行预测指标：")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print(classification_report(y_test, preds))
    print(confusion_matrix(y_test, preds))


#概率融合
     

    # # ========== 自动搜索最优权重 α ========== #
    # best_alpha = None
    # best_auc = -1
    # best_acc = -1

    # for alpha in [i / 10 for i in range(11)]:  # 0.0, 0.1, ..., 1.0
    #     probs_fusion = alpha * probs_feature + (1 - alpha) * probs
    #     preds_fusion = (probs_fusion >= 0.5).astype(int)

    #     auc = roc_auc_score(y_test, probs_fusion)
    #     acc = accuracy_score(y_test, preds_fusion)

    #     if auc > best_auc:  # 以AUC为优先标准
    #         best_auc = auc
    #         best_alpha = alpha
    #         best_acc = acc

    # print("\n===== 最优加权融合结果 =====")
    # print(f"Best alpha: {best_alpha}")
    # print("Best Accuracy:", best_acc)
    # print("Best ROC-AUC:", best_auc)

    # # 输出最优α下的详细指标
    # probs_fusion = best_alpha * probs_feature + (1 - best_alpha) * probs
    # preds_fusion = (probs_fusion >= 0.5).astype(int)

    # print("\n===== 最优融合分类报告 =====")
    # print(classification_report(y_test, preds_fusion))
    # print(confusion_matrix(y_test, preds_fusion))


    # 堆叠两个模型的输出作为新特征
    # probs_stack = np.vstack([probs_feature, probs]).T

    # # 用训练集拟合逻辑回归融合器
    # stack_model = LogisticRegression()
    # stack_model.fit(probs_stack, y_test)

    # # 预测
    # probs_fusion = stack_model.predict_proba(probs_stack)[:, 1]
    # preds_fusion = stack_model.predict(probs_stack)

    # print("Stacking Fusion Accuracy:", accuracy_score(y_test, preds_fusion))
    # print("Stacking Fusion ROC-AUC:", roc_auc_score(y_test, probs_fusion))
    # print(classification_report(y_test, preds_fusion))
    
    # ====== 临床特征模型 ======
    feature_results = bootstrap_ci(y_test, preds_feature, probs_feature, metrics)

    # ====== ECG 模型 ======
    ecg_results = bootstrap_ci(y_test, preds, probs, metrics)

    # ====== 融合模型（示例：平均融合） ======
    probs_fusion = (probs_feature + probs) / 2
    preds_fusion = (probs_fusion >= 0.5).astype(int)
    fusion_results = bootstrap_ci(y_test, preds_fusion, probs_fusion, metrics)


    # ========== 打印结果函数 ==========
    def print_results(name, results):
        print(f"\n{name} 模型结果:")
        for m, (mean, (lo, hi)) in results.items():
            print(f"{m}: {mean:.3f} [{lo:.3f}, {hi:.3f}]")

    print_results("临床特征", feature_results)
    print_results("ECG", ecg_results)
    print_results("融合", fusion_results)