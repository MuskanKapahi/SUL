import re
import nbformat as nbf
import sys

def main():
    notebook_path = 'data_processing_final.ipynb'
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = nbf.read(f, as_version=4)
    except FileNotFoundError:
        print("Notebook not found!")
        sys.exit(1)

    counter = 1
    # Regex specifically targets markdown headers starting with #, followed by a number and period
    # e.g., "### 1. Introduction" or "## 12. Conclusion"
    pattern = re.compile(r'^(#+)\s+\d+\.\s*(.*)', re.MULTILINE)
    
    for cell in nb.cells:
        if cell.cell_type == 'markdown':
            def replacer(match):
                nonlocal counter
                hashes = match.group(1)
                title = match.group(2)
                res = f"{hashes} {counter}. {title}"
                counter += 1
                return res
            
            new_source = pattern.sub(replacer, cell.source)
            cell.source = new_source

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print(f"Header renumbering complete. Unified sequence 1 to {counter - 1}.")

if __name__ == "__main__":
    main()
