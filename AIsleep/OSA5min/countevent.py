import xml.etree.ElementTree as ET

# 加载 XML 文件
file_path = "C:\\Users\SaberShuo\\Desktop\\cfs-visit5-800002-nsrr.xml"  # 替换为你的文件路径
tree = ET.parse(file_path)
root = tree.getroot()

# 初始化计数器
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

# 打印汇总结果
print("Event Summary:")
for event_type, count in event_counts.items():
    print(f"{event_type}: {count} occurrences")
print(f"Total Events: {total_events}")
