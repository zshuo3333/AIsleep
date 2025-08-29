import xml.etree.ElementTree as ET
import os
import glob
import numpy as np
def parse_annotation_file(file_path):
    """
    Parse the XML annotation file and extract relevant respiratory events and sleep stages.
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    events = []
    for scored_event in root.findall(".//ScoredEvent"):
        event_concept = scored_event.find("EventConcept").text
        start_time = float(scored_event.find("Start").text)
        duration = float(scored_event.find("Duration").text)
        event = {"concept": event_concept, "start": start_time, "duration": duration}
        
        # Add SpO2 details if available
        spO2_nadir = scored_event.find("SpO2Nadir")
        spO2_baseline = scored_event.find("SpO2Baseline")
        if spO2_nadir is not None:
            event["spO2_nadir"] = float(spO2_nadir.text)
        if spO2_baseline is not None:
            event["spO2_baseline"] = float(spO2_baseline.text)
        
        events.append(event)
    
    return events 

def calculate_osa_metrics(events, total_sleep_time_minutes):
    """
    Calculate OSA metrics such as AHI, minimum SpO2, and desaturation durations.
    """
    hypopnea_events = [e for e in events if "Hypopnea" in e["concept"]]
    spO2_events = [e for e in events if "SpO2 desaturation" in e["concept"]]
    
    # AHI calculation
    ahi = len(hypopnea_events) / (total_sleep_time_minutes / 60)
    
    # Minimum SpO2
    min_spO2 = min(e["spO2_nadir"] for e in spO2_events if "spO2_nadir" in e)
    
    # Total desaturation duration
    total_desaturation_duration = sum(e["duration"] for e in spO2_events)
    #是否患有OSA
    if ahi<5:
        osa=0
    elif ahi>5:
        osa=1
    
    return {
        "AHI": ahi,
        "Minimum SpO2": min_spO2,
        "Total Desaturation Duration (seconds)": total_desaturation_duration,
        "OSA": osa
    }

def main():
    # Path to the annotation file
    base_path = ""
    y=[]
    for file_name in os.listdir(base_path):
        file_path=os.path.join(base_path,file_name)
        tree=ET.parse(file_path)
        root=tree.getroot()
        duration_element = root.find(".//Duration")  # 查找第一个匹配的 <Duration>
        if duration_element is not None:
            duration_value = duration_element.text  # 获取标签的文本内容
            print(f"First <Duration> value: {duration_value}")
        else:
            print("No <Duration> tag found.")
        total_sleep_time_minutes = duration_value / 60 
        events = parse_annotation_file(file_path)
        metrics = calculate_osa_metrics(events, total_sleep_time_minutes)
        # print("OSA Diagnosis Metrics:")
        # print(f"AHI: {metrics['AHI']:.2f}")
        # print(f"Minimum SpO2: {metrics['Minimum SpO2']}%")
        # print(f"Total Desaturation Duration: {metrics['Total Desaturation Duration (seconds)']} seconds")
        print(f"osa or not:{metrics['OSA']}")
        y.append(metrics["OSA"])
        y=np.array(y)
        print(y.shape)
if __name__ == "__main__":
    main()
