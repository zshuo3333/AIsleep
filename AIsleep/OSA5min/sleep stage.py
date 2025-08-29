import xml.etree.ElementTree as ET

# 加载 XML 文件
file_path = "C:\\Users\SaberShuo\\Desktop\\cfs-visit5-800002-nsrr.xml"
# 替换为实际文件路径
tree = ET.parse(file_path)
root = tree.getroot()

# 提取睡眠阶段的开始和结束时间
sleep_stages = []

for scored_event in root.findall(".//ScoredEvent"):
    event_type = scored_event.find("EventType").text
    if event_type == "Stages|Stages":
        stage = scored_event.find("EventConcept").text
        start = float(scored_event.find("Start").text)  # 开始时间（秒）
        duration = float(scored_event.find("Duration").text)  # 持续时间（秒）
        end = start + duration  # 结束时间（秒）
        
        sleep_stages.append({
            "Stage": stage,
            "Start (s)": start,
            "End (s)": end
        })

# 打印提取的睡眠阶段信息
for stage in sleep_stages:
    print(f"Stage: {stage['Stage']}, Start: {stage['Start (s)']} s, End: {stage['End (s)']} s")
