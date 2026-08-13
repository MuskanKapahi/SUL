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

    cell_summary = """from sklearn.metrics import f1_score
import pandas as pd

# Creating a summary table
results = {
    "Logistic Regression": {
        "F1 Score": f1_score(y_test, lr_pred),
        "ROC-AUC": roc_auc_score(y_test, lr_prob)
    },
    "Naive Bayes": {
        "F1 Score": f1_score(y_test, nb_pred),
        "ROC-AUC": roc_auc_score(y_test, nb_prob)
    },
    "SVM": {
        "F1 Score": f1_score(y_test, svm_pred),
        "ROC-AUC": roc_auc_score(y_test, svm_prob)
    },
    "Random Forest": {
        "F1 Score": f1_score(y_test, rf_pred),
        "ROC-AUC": roc_auc_score(y_test, rf_prob)
    }
}

results_df = pd.DataFrame(results).T
display(results_df.sort_values(by="ROC-AUC", ascending=False))"""

    nb.cells.extend([
        nbf.v4.new_markdown_cell("### 9. Final Results Summary"),
        nbf.v4.new_markdown_cell("Below is the summarized table of all models sorted by their ROC-AUC performance:"),
        nbf.v4.new_code_cell(cell_summary)
    ])

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Summary table successfully appended to data_processing_final.ipynb")

if __name__ == "__main__":
    main()
