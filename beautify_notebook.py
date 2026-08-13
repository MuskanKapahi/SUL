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
        
    for cell in nb.cells:
        if cell.cell_type == 'code':
            source = cell.source
            
            # 1. Replace text classification_report with a styled DataFrame
            source = re.sub(
                r'print\(classification_report\(y_test,\s*(.*?)_pred\)\)',
                r"report = classification_report(y_test, \1_pred, output_dict=True)\n"
                r"display(pd.DataFrame(report).T.style.background_gradient(cmap='Blues').format(precision=3))",
                source
            )
            
            # 2. Remove ugly confusion matrix prints (since we plotted actual heatmaps for them)
            source = re.sub(r'print\("Confusion Matrix:"\)', r'', source)
            source = re.sub(r'print\(confusion_matrix\(y_test, (.*?)_pred\)\)', r'', source)
            
            # 3. Beautify initial load output
            source = re.sub(
                r'print\("Data loaded successfully. Shape:", df.shape\)',
                r"display(df.head(3).style.set_table_attributes('style=\"font-size: 10px\"'))\nprint('Data Shape:', df.shape)",
                source
            )
            
            # 4. Make Final Summary Table beautiful
            if 'results_df.sort_values(by="ROC-AUC"' in source and '.style' not in source: # Avoid doubling
                source = re.sub(
                    r'display\(results_df\.sort_values\(by="ROC-AUC", ascending=False\)\)',
                    r"display(results_df.sort_values(by='ROC-AUC', ascending=False).style.background_gradient(cmap='cubehelix').format(precision=3))",
                    source
                )
                
            cell.source = source

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Notebook successfully beautified!")

if __name__ == "__main__":
    main()
