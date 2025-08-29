import xml.etree.ElementTree as ET
import numpy as np
import os
from tqdm import tqdm
import mne
import xmltodict
# 加载 XML 文件，找到N1前五分钟的点
def extract_time(xml_file_path): 
    xml_file_path = xml_file_path  # 替换为实际路径
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    # 找到第一个 N1 阶段（Stage 1 sleep）
    n1_start_time = None

    for scored_event in root.findall(".//ScoredEvent"):
        event_type = scored_event.find("EventType").text
        event_concept = scored_event.find("EventConcept").text
        if event_type == "Stages|Stages" and event_concept == "Stage 1 sleep|1":
            n1_start_time = float(scored_event.find("Start").text)
            break

    if n1_start_time is not None:
        start_time = max(0, n1_start_time - 300)  # 前 5 分钟起点，确保不低于 0 秒
        end_time = n1_start_time
        print(f"First N1 stage starts at {n1_start_time} seconds.")
        print(f"Extracting data from {start_time} to {end_time} seconds.")
    else:
        print("No N1 stage found in the file.")
    return start_time,end_time,n1_start_time
    # 假设心电图数据文件路径
def extract_data(ecg_file_path,file_name,start_time,end_time,n1_start_time):
    
    ecg_file_path = os.path.join(ecg_file_path,file_name)  # 替换为实际路径
    
    start_time=start_time
    end_time=end_time
    n1_start_time=n1_start_time
    sampling_rate = 100  # 每秒 100 采样点

    # 加载心电图数据 (假设 CSV 格式，每行一个采样点)
    ecg_data = np.loadtxt(ecg_file_path, delimiter=",")

    # 计算采样点范围
    if n1_start_time is not None:
        start_sample = int(start_time * sampling_rate)
        end_sample = int(end_time * sampling_rate)
        extracted_ecg = ecg_data[start_sample:end_sample]

        # 保存提取的心电图数据
        save_base_path = ""
        file_name=os.path.splitext(file_name)[0]+".csv"
        output_path=os.path.join(save_base_path,file_name)
        np.savetxt(output_path, extracted_ecg, delimiter=",")
        print(f"Extracted ECG data saved to {output_path}")
    else:
        print("Unable to extract ECG data as no N1 stage was found.")
extracted_channels = {}

def preprocess_signal(signal, sfreq):
    # 带通滤波器（0.5-40Hz）
    signal = mne.filter.filter_data(signal, sfreq, l_freq=0.5, h_freq=40, verbose=False)
    
    # 去除基线漂移
    signal = signal - np.polyval(np.polyfit(np.arange(len(signal)), signal, 1), np.arange(len(signal)))

    # Z-score标准化，计算95%数据点的Z-score
    lower_bound = np.percentile(signal, 2.5)
    upper_bound = np.percentile(signal, 97.5)
    trimmed_signal = signal[(signal >= lower_bound) & (signal <= upper_bound)]
    mean = np.mean(trimmed_signal)
    std = np.std(trimmed_signal)
    signal = (signal - mean) / std
    
    # 将信号幅度归一化到 [-1, 1]
    min_val = np.min(signal)
    max_val = np.max(signal)
    signal = 2 * (signal - min_val) / (max_val - min_val) - 1
    
    return signal

# def extract(data_file, anno_file):
#     try:
#         # 优先尝试提取 ECG2 通道
#         raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG2'])
#         if len(raw_data.ch_names) == 0:
#             # 如果 ECG2 不存在，尝试提取 ECG1 通道
#             raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG1'])
#         if len(raw_data.ch_names) == 0:
#             # 如果上述通道都不存在，记录错误并返回空
#             with open("error_cfs.txt", 'a+') as f:
#                 f.write(data_file + '\n')
#             return [], [], [], []
#     except Exception as e:
#         with open("error_cfs.txt", 'a+') as f:
#             f.write(data_file + '\n')
#         return [], [], [], []

#     # 记录提取的通道
#     channel_name = raw_data.ch_names[0]
#     if channel_name not in extracted_channels:
#         extracted_channels[channel_name] = 0
#     extracted_channels[channel_name] += 1

#     raw_data.resample(sfreq=100)
#     sf = raw_data.info["sfreq"]
    
#     # 将信号转换为 uV 单位
#     signal_uV = raw_data.get_data(picks=[raw_data.ch_names[0]], units='uV').flatten()
    
#     # 对信号进行预处理
#     preprocessed_signal = preprocess_signal(signal_uV, sf)
#     raw_data._data = preprocessed_signal.reshape(1, -1)
        
        
def main():
    xml_path=""
    ecg_path=""
    data_5min_point=[]
    for file_name in os.listdir(xml_path):
        file_name=os.path.join(xml_path,file_name)
        data_5min_point.append(extract_time(file_name))
    for file_name in os.listdir(ecg_path):
        epoch=0
        start_time,end_time,n1_start_time=data_5min_point(epoch)   
        epoch=epoch+1
        extract_data(ecg_path,file_name,start_time,end_time,n1_start_time)
if __name__=='__main__':
    main()