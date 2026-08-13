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

    cell_xgb = """!pip install xgboost
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("Training XGBoost...")
xgb_model = XGBClassifier(
    max_depth=4,
    learning_rate=0.05,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(X_train_res, y_train_res)

xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:,1]

print("\\n" + "="*40)
print("XGBoost Results:")
print(classification_report(y_test, xgb_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, xgb_prob))
print("Confusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))"""

    nb.cells.extend([
        nbf.v4.new_markdown_cell("### 10. Bonus: XGBoost Assessment\\nXGBoost is widely considered the best standard machine learning algorithm for tabular dataset problems like Fraud Detection."),
        nbf.v4.new_code_cell(cell_xgb)
    ])

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("XGBoost successfully appended to data_processing_final.ipynb")

if __name__ == "__main__":
    main()
