import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)
import shap
import matplotlib.pyplot as plt

# ==================== 数据集 ==================== #
class Dataset_feature(Dataset):
    def __init__(self, data):
        self.labels = data["shhs-osa"]
        selected_features = ["nsrr_age", "shhs-sex", "nsrr_bmi"]
        self.features = selected_features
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
def load_split_data(feature_path, test_size=0.3, random_state=42):
    feature_data = pd.read_csv(feature_path)
    train_feature, test_feature = train_test_split(
        feature_data, test_size=test_size, random_state=random_state
    )

    train_dataset = Dataset_feature(train_feature)
    test_dataset = Dataset_feature(test_feature)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

    return train_loader, test_loader, train_dataset.features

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
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "gamma": [0, 0.1, 0.2],
        "min_child_weight": [1, 3, 5],
    }

    xgb = XGBClassifier(random_state=random_state, n_jobs=-1, use_label_encoder=False, eval_metric="logloss")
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
    # 加载数据
    train_loader, test_loader, feature_names = load_split_data(
        r"AIsleep\data\shhs-feature.csv"
    )

    # 训练集
    X_train, y_train = dataloader_to_numpy(train_loader)
    best_model = tune_xgb(X_train, y_train)
    best_model.save_model(r"AIsleep\model\shhs_model_feature.json")

    # 测试集
    X_test, y_test = dataloader_to_numpy(test_loader)
    preds = best_model.predict(X_test)
    probs = best_model.predict_proba(X_test)[:, 1]

    print("\n使用临床特征进行预测指标：")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print(classification_report(y_test, preds))
    print(confusion_matrix(y_test, preds))

    # ==================== SHAP 可解释性分析 ==================== #
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)

    # 1. 特征重要性 (bar plot)
    shap.summary_plot(
        shap_values, 
        X_test, 
        feature_names=feature_names,
        show=False
    )
    plt.savefig(r"AIsleep\picture\shhs_shap_summary_dot.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- summary 条形图（平均绝对值，强度） ---
    shap.summary_plot(
        shap_values, 
        X_test, 
        feature_names=feature_names, 
        plot_type="bar",
        show=False
    )
    plt.savefig(r"AIsleep\picture\shhs_shap_summary_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. 单个样本解释 (force_plot)
    sample_idx = 0
    shap.force_plot(
        explainer.expected_value,
        shap_values[sample_idx, :],
        X_test[sample_idx, :],
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    plt.savefig(r"AIsleep\picture\shhs_shap_force.png", dpi=300, bbox_inches="tight")
    plt.close()
