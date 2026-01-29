import json
from pathlib import Path

def check_keys(source, ann_path):
    print(f"\n--- Checking keys in {source} ---")
    data = json.load(open(ann_path, 'r', encoding='utf-8'))
    task = data[0]
    print(f"Keys: {list(task.keys())}")
    if 'bbox' in task:
        print(f"bbox: {task['bbox']}")
    else:
        print("bbox NOT FOUND")
        
    if 'transcription' in task:
        print(f"transcription: {task['transcription']}")
    else:
        print("transcription NOT FOUND")

check_keys('d1', 'stupid_again/annotations/d1_annotations.json')
check_keys('d4', 'stupid_again/annotations/d4_annotations.json')
