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

    cell_xgb_sum = """from sklearn.metrics import f1_score
import pandas as pd

results["XGBoost"] = {
    "F1 Score": f1_score(y_test, xgb_pred),
    "ROC-AUC": roc_auc_score(y_test, xgb_prob)
}

results_df = pd.DataFrame(results).T
display(results_df.sort_values(by="ROC-AUC", ascending=False))"""

    nb.cells.extend([
        nbf.v4.new_markdown_cell("### 11. Final Summary (Including XGBoost)"),
        nbf.v4.new_code_cell(cell_xgb_sum)
    ])

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("XGBoost Summary successfully appended to data_processing_final.ipynb")

if __name__ == "__main__":
    main()
