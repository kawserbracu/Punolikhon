"""Filter detection_test_fixed.json to only images with labels."""
import json

d = json.load(open('stupid_again/manifests_combined/detection_test_fixed.json', 'r', encoding='utf-8'))
labeled = [i for i in d['items'] if any(l.strip() for l in i.get('labels',[]))]
print(f'Filtering: {len(d["items"])} -> {len(labeled)} images with labels')

out = {'items': labeled}
with open('stupid_again/manifests_combined/detection_test_labeled_only.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print('Saved to detection_test_labeled_only.json')
