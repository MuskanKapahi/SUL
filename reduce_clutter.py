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
            if 'LogisticRegression' in cell.source and 'lr_model' in cell.source:
                cell.source = """from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

print("Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_res, y_train_res)
lr_pred = lr_model.predict(X_test)

display(pd.DataFrame(classification_report(y_test, lr_pred, output_dict=True)).transpose().round(3))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, lr_pred), annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=0.5)
plt.title('Logistic Regression - Confusion Matrix', pad=10)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()"""

            elif 'GaussianNB' in cell.source and 'nb_model' in cell.source:
                cell.source = """from sklearn.naive_bayes import GaussianNB
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

print("Training Naive Bayes...")
nb_model = GaussianNB()
nb_model.fit(X_train_res, y_train_res)
nb_pred = nb_model.predict(X_test)

display(pd.DataFrame(classification_report(y_test, nb_pred, output_dict=True)).transpose().round(3))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, nb_pred), annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=0.5)
plt.title('Naive Bayes - Confusion Matrix', pad=10)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()"""

            elif 'SVC' in cell.source and 'svm_model' in cell.source:
                cell.source = """from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

print("Training SVM...")
svm_model = SVC(random_state=42)
svm_model.fit(X_train_res, y_train_res)
svm_pred = svm_model.predict(X_test)

display(pd.DataFrame(classification_report(y_test, svm_pred, output_dict=True)).transpose().round(3))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, svm_pred), annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=0.5)
plt.title('SVM - Confusion Matrix', pad=10)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()"""

            elif 'RandomForestClassifier' in cell.source and 'rf_model' in cell.source:
                cell.source = """from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

print("Training Random Forest...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_res, y_train_res)
rf_pred = rf_model.predict(X_test)

display(pd.DataFrame(classification_report(y_test, rf_pred, output_dict=True)).transpose().round(3))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=0.5)
plt.title('Random Forest - Confusion Matrix', pad=10)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()"""

            elif 'XGBClassifier' in cell.source and 'xgb_model' in cell.source:
                cell.source = """!pip install xgboost -q
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("Training XGBoost...")
xgb_model = XGBClassifier(max_depth=4, learning_rate=0.05, n_estimators=200, subsample=0.8, colsample_bytree=0.8, random_state=42)
xgb_model.fit(X_train_res, y_train_res)
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:,1]

print(f"XGBoost ROC-AUC Score: {roc_auc_score(y_test, xgb_prob):.3f}\\n")
display(pd.DataFrame(classification_report(y_test, xgb_pred, output_dict=True)).transpose().round(3))

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, xgb_pred), annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=0.5)
plt.title('XGBoost - Confusion Matrix', pad=10)
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()"""

            elif 'results_df.sort_values(by="ROC-AUC"' in cell.source:
                cell.source = """import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

fig, ax = plt.subplots(figsize=(8, 5))
final_df = results_df.sort_values(by='ROC-AUC', ascending=False)

sns.barplot(x='ROC-AUC', y=final_df.index, data=final_df, palette='mako', ax=ax)
ax.set_title('Final Model Performance Evaluation', fontsize=14, fontweight='bold', pad=15)
ax.set_xlim(0, 1.1)

# Annotate bars
for p in ax.patches:
    ax.annotate(f"{p.get_width():.3f}", 
                (p.get_width() + 0.02, p.get_y() + p.get_height() / 2.), 
                ha='left', va='center', 
                color='black', fontweight='bold')

sns.despine()
plt.tight_layout()
plt.show()

display(final_df.round(3))"""

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Notebook clutters dramatically reduced!")

if __name__ == "__main__":
    main()
