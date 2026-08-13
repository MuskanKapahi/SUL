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

    cell_roc = """from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt

# Getting probabilities / decision values
lr_prob = lr_model.predict_proba(X_test)[:,1]
nb_prob = nb_model.predict_proba(X_test)[:,1]
rf_prob = rf_model.predict_proba(X_test)[:,1]
svm_prob = svm_model.decision_function(X_test)

print("ROC-AUC Scores:")
print("Logistic:", roc_auc_score(y_test, lr_prob))
print("Naive Bayes:", roc_auc_score(y_test, nb_prob))
print("SVM:", roc_auc_score(y_test, svm_prob))
print("Random Forest:", roc_auc_score(y_test, rf_prob))

# Plotting the ROC Curves
plt.figure(figsize=(10, 8))

# Logistic Regression
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, lr_prob):.2f})')

# Naive Bayes
fpr_nb, tpr_nb, _ = roc_curve(y_test, nb_prob)
plt.plot(fpr_nb, tpr_nb, label=f'Naive Bayes (AUC = {roc_auc_score(y_test, nb_prob):.2f})')

# SVM
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_prob)
plt.plot(fpr_svm, tpr_svm, label=f'SVM (AUC = {roc_auc_score(y_test, svm_prob):.2f})')

# Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_score(y_test, rf_prob):.2f})')

# Formatting the plot
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()"""

    nb.cells.extend([
        nbf.v4.new_markdown_cell("### 8. ROC-AUC Scores & Curve Visualisation"),
        nbf.v4.new_code_cell(cell_roc)
    ])

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("ROC Visualizations successfully appended to data_processing_final.ipynb")

if __name__ == "__main__":
    main()
