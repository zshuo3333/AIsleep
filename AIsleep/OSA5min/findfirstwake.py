import xml.etree.ElementTree as ET

# 加载 XML 文件
file_path ="C:\\Users\\SaberShuo\\Desktop\\cfs-visit5-800002-nsrr.xml"   # 替换为你的文件路径
tree = ET.parse(file_path)
root = tree.getroot()

# 查找第一个 "Wake" 事件并提取 duration
def get_first_wake_duration(root):
    for event in root.findall(".//ScoredEvent"):
        event_concept = event.find("EventConcept")
        duration = event.find("Duration")
        if event_concept is not None and "Wake" in event_concept.text:
            return float(duration.text) if duration is not None else None

# 获取结果
first_wake_duration = get_first_wake_duration(root)
print(f"The duration of the first Wake event is: {first_wake_duration} seconds")
