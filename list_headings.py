import json

with open("data_processing_final.ipynb", "r", encoding="utf-8") as f:
    notebook = json.load(f)

for cell in notebook['cells']:
    if cell['cell_type'] == 'markdown':
        source = cell['source']
        if isinstance(source, list):
            source_text = "".join(source)
        else:
            source_text = source
            
        for line in source_text.split("\n"):
            if line.strip().startswith("#"):
                print(line.strip())
