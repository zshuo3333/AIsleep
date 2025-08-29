import os
import numpy as np
from tqdm import tqdm
import mne
import xmltodict
import pandas as pd

# 加载 ECG 数据和睡眠分期数据
ecg_file = "ecg_data.csv"  # 替换为你的 ECG 文件路径
sleep_stage_file = "sleep_stage_data.csv"  # 替换为你的睡眠分期文件路径

# 假设 ECG 数据包含 "timestamp" 和 "ecg_signal"
ecg_data = pd.read_csv(ecg_file)
# 假设睡眠分期包含 "timestamp" 和 "stage"
sleep_stages = pd.read_csv(sleep_stage_file)

# 确保时间戳格式一致，转换为 datetime 格式
ecg_data["timestamp"] = pd.to_datetime(ecg_data["timestamp"])
sleep_stages["timestamp"] = pd.to_datetime(sleep_stages["timestamp"])

# 找到所有 N1 阶段的时间戳
n1_timestamps = sleep_stages[sleep_stages["stage"] == "N1"]["timestamp"]

# 定义一个函数提取 N1 阶段前 5 分钟的 ECG 数据
def extract_ecg_before_n1(n1_time, ecg_data, duration_minutes=5):
    start_time = n1_time - pd.Timedelta(minutes=duration_minutes)
    end_time = n1_time
    # 提取该时间范围的 ECG 数据
    return ecg_data[(ecg_data["timestamp"] >= start_time) & (ecg_data["timestamp"] < end_time)]

# 遍历所有 N1 时间点，提取对应的 ECG 数据
all_n1_segments = []
for n1_time in n1_timestamps:
    segment = extract_ecg_before_n1(n1_time, ecg_data)
    if not segment.empty:
        all_n1_segments.append(segment)

# 将所有片段合并为一个 DataFrame
result = pd.concat(all_n1_segments, ignore_index=True)

# 保存提取的结果到文件
result.to_csv("n1_before_5min_ecg.csv", index=False)

print("提取完成，结果已保存到 n1_before_5min_ecg.csv")
