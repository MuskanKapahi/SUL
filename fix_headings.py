import nbformat as nbf
import re

notebook_path = 'data_processing_final.ipynb'
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'markdown':
        # Safely extract the numbering prefix (e.g., "### 21.") and replace the giant text
        if "XGBoost" in cell.source and "Bonus" in cell.source:
            match = re.search(r'(#+\s*\d+\.)', cell.source)
            prefix = match.group(1) if match else "### 21."
            cell.source = f"{prefix} XGBoost Evaluation\\n\\nXGBoost is a state-of-the-art model for tabular fraud data."
        
        elif "Final Summary" in cell.source:
            match = re.search(r'(#+\s*\d+\.)', cell.source)
            prefix = match.group(1) if match else "### 22."
            cell.source = f"{prefix} Final Results Summary\\n\\nBelow is the consolidated performance table across all deployed models."

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
    
print("Headings fixed and formatted properly.")
