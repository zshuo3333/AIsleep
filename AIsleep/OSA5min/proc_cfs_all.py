import os
import numpy as np
from tqdm import tqdm
import mne
import xmltodict
import xml.etree.ElementTree as ET

# 用于统计提取的通道数量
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

def extract(data_file, anno_file):
    try:
        # 优先尝试提取 ECG2 通道
        raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG2'])
        if len(raw_data.ch_names) == 0:
            # 如果 ECG2 不存在，尝试提取 ECG1 通道
            raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG1'])
        if len(raw_data.ch_names) == 0:
            # 如果上述通道都不存在，记录错误并返回空
            with open("error_cfs.txt", 'a+') as f:
                f.write(data_file + '\n')
            return [], [], [], []
    except Exception as e:
        with open("error_cfs.txt", 'a+') as f:
            f.write(data_file + '\n')
        return [], [], [], []

    # 记录提取的通道
    channel_name = raw_data.ch_names[0]
    if channel_name not in extracted_channels:
        extracted_channels[channel_name] = 0
    extracted_channels[channel_name] += 1

    raw_data.resample(sfreq=100)
    sf = raw_data.info["sfreq"]
    
    # 将信号转换为 uV 单位
    signal_uV = raw_data.get_data(picks=[raw_data.ch_names[0]], units='uV').flatten()
    
    # 对信号进行预处理
    preprocessed_signal = preprocess_signal(signal_uV, sf)
    raw_data._data = preprocessed_signal.reshape(1, -1)

    ### XML-NSRR type
    with open(anno_file, 'r') as f:
        xml_text = f.read()
    json_text = xmltodict.parse(xml_text)
    events_list = dict(json_text)['PSGAnnotation']["ScoredEvents"]['ScoredEvent']
    
    sleep_stages = []
    arousal_events = []
    respiratory_events = []
    
    for event in events_list:
        event_type = event["EventType"]
        event_concept = event["EventConcept"]
        event_start = float(event["Start"])
        event_duration = float(event["Duration"])
        
        # 提取睡眠分期事件
        if event_type == "Stages|Stages":
            sleep_stages.append((event_start, event_duration, event_concept))
        
        # 提取觉醒事件
        if 'Arousal' in event_concept:
            arousal_events.append((event_start, event_duration))
        
        # 提取呼吸事件
        if event_concept in [
            "SpO2 desaturation|SpO2 desaturation", "SpO2 artifact|SpO2 artifact",
            "Obstructive apnea|Obstructive Apnea", "Central apnea|Central Apnea",
            "Hypopnea|Hypopnea", "Mixed apnea|Mixed Apnea"
        ]:
            if event_concept == "SpO2 artifact|SpO2 artifact":
                label = 1
            elif event_concept == "SpO2 desaturation|SpO2 desaturation":
                label = 2
            elif event_concept == "Hypopnea|Hypopnea":
                label = 3
            elif event_concept == "Obstructive apnea|Obstructive Apnea":
                label = 4
            elif event_concept == "Central apnea|Central Apnea":
                label = 5
            elif event_concept == "Mixed apnea|Mixed Apnea":
                label = 6
            respiratory_events.append((event_start, event_duration, label))

    # Ensure we cover the entire duration of the sleep study
    start_time = sleep_stages[0][0]
    end_time = sleep_stages[-1][0] + sleep_stages[-1][1]
    
    epochs_count = int(np.ceil((end_time - start_time) / 30))
    
    sleep_stage_labels = np.full(epochs_count, -1)  # Initialize with -1 to indicate missing data
    
    for start, duration, concept in sleep_stages:
        label_start_epoch = int((start - start_time) / 30)
        label_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(label_start_epoch, min(label_end_epoch + 1, epochs_count)):  # Ensure we don't exceed array bounds
            if concept == 'Wake|0':
                label = 0
            elif concept == 'Stage 1 sleep|1':
                label = 1
            elif concept == 'Stage 2 sleep|2':
                label = 2
            elif concept == 'Stage 3 sleep|3':
                label = 3
            elif concept == 'Stage 4 sleep|4':
                label = 3  # Combine Stage 3 and Stage 4
            elif concept == 'REM sleep|5':
                label = 4
            sleep_stage_labels[epoch] = label
    
    # Mark segments without valid sleep stage data
    valid_indices = sleep_stage_labels != -1

    # 初始化觉醒标签
    arousal_labels = np.zeros(epochs_count, dtype=int)
    
    # 生成觉醒标签
    for start, duration in arousal_events:
        arousal_start_epoch = int((start - start_time) / 30)
        arousal_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(arousal_start_epoch, min(arousal_end_epoch + 1, epochs_count)):  # Ensure we don't exceed array bounds
            if epoch < len(arousal_labels):
                arousal_labels[epoch] = 1

    # 初始化呼吸标签
    respiratory_labels = np.zeros(epochs_count, dtype=int)

    # 生成呼吸标签
    for start, duration, label in respiratory_events:
        respiratory_start_epoch = int((start - start_time) / 30)
        respiratory_end_epoch = int((start + duration - start_time) / 30)
        for epoch in range(respiratory_start_epoch, min(respiratory_end_epoch + 1, epochs_count)):  # Ensure we don't exceed array bounds
            if epoch < len(respiratory_labels):
                respiratory_labels[epoch] = label

    # 去除开始的60帧和最后的60帧
    valid_indices[:60] = False
    valid_indices[-60:] = False

    try:
        uV_data = raw_data._data[0].reshape(1, -1)
        x_data = uV_data[:, :epochs_count * 30 * int(sf)].reshape(epochs_count, 1, 30 * int(sf))
        y_data = sleep_stage_labels[valid_indices]
        arousal_labels = arousal_labels[valid_indices]
        respiratory_labels = respiratory_labels[valid_indices]

        return x_data[valid_indices], y_data, arousal_labels, respiratory_labels
    except Exception as e:
        with open("error_cfs.txt", 'a+') as f:
            f.write(data_file + '\t' + str(raw_data.info.ch_names) + '\n')
        return [], [], [], []

# if __name__ == '__main__':
#     data_path = '/data1/1shared/xiedonglin/NSRR/cfs/polysomnography/edfs'
#     label_path = '/data1/1shared/xiedonglin/NSRR/cfs/polysomnography/annotations-events-nsrr'
#     save_path = '/data1/1shared/xiedonglin/sleep_data_v5/03cfs'
#     os.makedirs(save_path, exist_ok=True)

#     records = os.listdir(data_path)
#     annos = [x.split('.')[0]+'-nsrr.xml' for x in records]

#     for i in tqdm(range(len(records))):
#         if os.path.exists(os.path.join(label_path, annos[i])):
#             x_data, y_data, arousal_labels, respiratory_labels = extract(os.path.join(data_path, records[i]), os.path.join(label_path, annos[i]))
#             if len(x_data) > 0:
#                 np.savez(os.path.join(save_path, records[i].split('.')[0]), x=x_data, y=y_data, arousal=arousal_labels, respiratory=respiratory_labels)
    
#     # 输出统计信息
#     print("Extracted channels and their counts:")
#     for channel, count in extracted_channels.items():
#         print(f"{channel}: {count}")



import mne

def extract_n1_segment(data_file, anno_file, log_file="error_cfs.txt", sfreq=100):
    """
    提取特定睡眠阶段（如 N1 阶段）的前 5 分钟信号。
    
    Args:
        data_file (str): EDF 数据文件路径。
        anno_file (str): 注释文件路径。
        log_file (str): 日志文件路径。
        sfreq (int): 目标采样频率，默认 100 Hz。
        
    Returns:
        np.ndarray: 裁剪后的信号数据（单位为 uV）。
        float: 裁剪后的信号采样频率。
        str: 通道名称。
    """
    try:
        # 加载 EDF 数据，优先提取 ECG2 通道
        raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG2'])
        if len(raw_data.ch_names) == 0:
            raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG1'])
        if len(raw_data.ch_names) == 0:
            with open(log_file, 'a+') as f:
                f.write(f"{data_file}: Missing ECG2 and ECG1\n")
            return [], [], []
    except Exception as e:
        with open(log_file, 'a+') as f:
            f.write(f"{data_file}: {str(e)}\n")
        return [], [], []
    
    # 加载注释文件
    try:
        annotations = mne.read_annotations(anno_file)
        raw_data.set_annotations(annotations)
    except Exception as e:
        with open(log_file, 'a+') as f:
            f.write(f"{anno_file}: Failed to load annotations - {str(e)}\n")
        return [], [], []

    # 找到 N1 阶段的起点
    n1_start_time = None
    for annot in annotations:
        if annot['description'] == 'N1':
            n1_start_time = annot['onset']  # 获取 N1 阶段起点时间（秒）
            break

    if n1_start_time is None:
        with open(log_file, 'a+') as f:
            f.write(f"{anno_file}: No N1 phase found\n")
        return [], [], []

    # 提取 N1 阶段前 5 分钟数据
    start_sample = int(n1_start_time * sfreq)  # 起点样本索引
    end_sample = start_sample + int(5 * 60 * sfreq)  # 结束样本索引
    signal_length = raw_data.n_times

    if end_sample > signal_length:
        with open(log_file, 'a+') as f:
            f.write(f"{data_file}: N1 phase exceeds data length\n")
        return [], [], []

    # 裁剪数据
    cropped_data = raw_data.copy().crop(tmin=n1_start_time -5 * 60, tmax=n1_start_time)
    signal_uV = cropped_data.get_data(picks=[raw_data.ch_names[0]], units='uV').flatten()

    return signal_uV#, cropped_data.info['sfreq'], raw_data.ch_names[0]

def extract_n1_segment(data_file, anno_file, log_file="error_cfs.txt", sfreq=100):
    """
    提取特定睡眠阶段（如 N1 阶段）的前 5 分钟信号。
    
    Args:
        data_file (str): EDF 数据文件路径。
        anno_file (str): 注释文件路径（XML 格式）。
        log_file (str): 日志文件路径。
        sfreq (int): 目标采样频率，默认 100 Hz。
        
    Returns:
        np.ndarray: 裁剪后的信号数据（单位为 uV）。
        float: 裁剪后的信号采样频率。
        str: 通道名称。
    """
    try:
        # 加载 EDF 数据，优先提取 ECG2 通道
        raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG2'])
        if len(raw_data.ch_names) == 0:
            raw_data = mne.io.read_raw_edf(data_file, preload=True, verbose=False, include=['ECG1'])
        if len(raw_data.ch_names) == 0:
            with open(log_file, 'a+') as f:
                f.write(f"{data_file}: Missing ECG2 and ECG1\n")
            return [], [], []
    except Exception as e:
        with open(log_file, 'a+') as f:
            f.write(f"{data_file}: {str(e)}\n")
        return [], [], []
    
    # 加载注释文件（使用 xmltodict）
    # try:
    #     with open(anno_file, 'r') as f:
    #         annotations_dict = xmltodict.parse(f.read())
        
    #     # 假设注释文件结构是这样的：
    #     # <annotations>
    #     #   <event>
    #     #     <start_time>...</start_time>
    #     #     <end_time>...</end_time>
    #     #     <label>N1</label>
    #     #   </event>
    #     #   <!-- 更多事件 -->
    #     # </annotations>
        
    #     n1_start_time = None
    #     for event in annotations_dict['PSGAnnotation']["ScoredEvents"]['ScoredEvent']:
    #         if event['label'] == 'N1':
    #             n1_start_time = float(event['start_time'])  # 获取 N1 阶段起点时间（秒）
    #             break

    # except Exception as e:
    #     with open(log_file, 'a+') as f:
    #         f.write(f"{anno_file}: Failed to load annotations - {str(e)}\n")
    #     return [], [], []

    # if n1_start_time is None:
    #     with open(log_file, 'a+') as f:
    #         f.write(f"{anno_file}: No N1 phase found\n")
    #     return [], [], []
    tree = ET.parse(anno_file)
    root = tree.getroot()

    # 找到第一个 N1 阶段（Stage 1 sleep）
    n1_start_time = None
    try:
        # 解析 XML 或者其他数据文件，查找 N1 阶段的起始时间
        for scored_event in root.findall(".//ScoredEvent"):
            event_type = scored_event.find("EventType").text
            event_concept = scored_event.find("EventConcept").text
            if event_type == "Stages|Stages" and event_concept == "Stage 1 sleep|1":
                n1_start_time = float(scored_event.find("Start").text)
                break

        if n1_start_time is not None:
            # 提取前 5 分钟的数据
            start_time = max(0, n1_start_time - 300)  # 前 5 分钟起点，确保不低于 0 秒
            end_time = n1_start_time
            print(f"First N1 stage starts at {n1_start_time} seconds.")
            print(f"Extracting data from {start_time} to {end_time} seconds.")
            
            # 计算样本的起止索引
            start_sample = int(start_time * sfreq)  # 起点样本索引
            end_sample = int(n1_start_time * sfreq)  # 结束样本索引
            signal_length = raw_data.n_times

            if end_sample > signal_length:
                with open(log_file, 'a+') as f:
                    f.write(f"{data_file}: N1 phase exceeds data length\n")
                return [], [], []

            # 裁剪数据
            cropped_data = raw_data.copy().crop(tmin=n1_start_time - 5 * 60, tmax=n1_start_time)
            signal_uV = cropped_data.get_data(picks=[raw_data.ch_names[0]], units='uV').flatten()

            return signal_uV  # 返回处理后的信号数据

        else:
            # 如果没有找到N1阶段，跳过该文件
            print(f"No N1 stage found in {data_file}. Skipping this file.")
            return [], [], []

    except Exception as e:
        # 如果发生其他异常（如文件读取错误等），记录日志并跳过该文件
        with open(log_file, 'a+') as f:
            f.write(f"{data_file}: Error processing file - {str(e)}\n")
        print(f"Error processing {data_file}: {str(e)}. Skipping this file.")
        return [], [], []
def get_first_wake_duration(root):
    for event in root.findall(".//ScoredEvent"):
        event_concept = event.find("EventConcept")
        duration = event.find("Duration")
        if event_concept is not None and "Wake" in event_concept.text:
            return float(duration.text) if duration is not None else None
def parse_annotation_file(file_path):
    """
    Parse the XML annotation file and extract relevant respiratory events and sleep stages.
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    event_counts = {
    "Obstructive Apnea": 0,
    "Central Apnea": 0,
    "Mixed Apnea": 0,
    "Hypopnea": 0
}

# 遍历所有事件
    for event in root.findall(".//ScoredEvent"):
        event_concept = event.find("EventConcept")
        if event_concept is not None:
            concept_text = event_concept.text.lower()
            if "obstructive apnea" in concept_text:
                event_counts["Obstructive Apnea"] += 1
            elif "central apnea" in concept_text:
                event_counts["Central Apnea"] += 1
            elif "mixed apnea" in concept_text:
                event_counts["Mixed Apnea"] += 1
            elif "hypopnea" in concept_text:
                event_counts["Hypopnea"] += 1

# 计算总数
            total_events = sum(event_counts.values())
    return total_events 
def calcualte_total_sleep_time(file_path):
    tree=ET.parse(file_path)
    root=tree.getroot() 
    duration_element = root.find(".//Duration")  # 查找第一个匹配的 <Duration>
    if duration_element is not None:
        duration_value = duration_element.text  # 获取标签的文本内容
        print(f"First <Duration> value: {duration_value}")
    else:
        print("No <Duration> tag found.")
    firstwake_value=get_first_wake_duration(root)
    # Total sleep time in minutes (you may need to calculate this from sleep stages)
    total_sleep_time_minutes = (duration_value-firstwake_value) / 60  # Example value; adjust based on your data
    return total_sleep_time_minutes
def calculate_osa_metrics(events, total_sleep_time_minutes):

    # AHI calculation
    ahi = events / (total_sleep_time_minutes / 60)
    #是否患有OSA
    if ahi<5:
        osa=0
    elif ahi>5:
        osa=1
    return osa
if __name__ == '__main__':
    data_path = ''
    label_path = ''
    save_path = ''
    os.makedirs(save_path, exist_ok=True)
    records=os.listdir(data_path)
    annos = [x.split('.')[0]+'-nsrr.xml' for x in records]
    for i in tqdm(range(len(records))):
        if os.path.exists(os.path.join(label_path,annos[i])):
            x_data=extract_n1_segment(os.path.join(data_path,records[i]))
            events=parse_annotation_file(os.path.join(label_path,annos[i]))
            total_sleep_time_minutes=calcualte_total_sleep_time(os.path.join(label_path,annos[i]))
            y_data=calculate_osa_metrics(events,total_sleep_time_minutes)
            if len(x_data) > 0:
                np.savez(os.path.join(save_path, records[i].split('.')[0]), x=x_data, y=y_data)
            