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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Classification Report Heatmap
report = classification_report(y_test, lr_pred, output_dict=True)
df_report = pd.DataFrame(report).transpose().drop('support', axis=1) # Drop support column
sns.heatmap(df_report, annot=True, cmap='Blues', fmt='.2f', cbar=False, ax=axes[0])
axes[0].set_title('Logistic Regression - Classification Report', fontsize=14, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='coolwarm', ax=axes[1], cbar=False)
axes[1].set_title('Logistic Regression - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

report = classification_report(y_test, nb_pred, output_dict=True)
df_report = pd.DataFrame(report).transpose().drop('support', axis=1)
sns.heatmap(df_report, annot=True, cmap='Greens', fmt='.2f', cbar=False, ax=axes[0])
axes[0].set_title('Naive Bayes - Classification Report', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, nb_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='summer', ax=axes[1], cbar=False)
axes[1].set_title('Naive Bayes - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

report = classification_report(y_test, svm_pred, output_dict=True)
df_report = pd.DataFrame(report).transpose().drop('support', axis=1)
sns.heatmap(df_report, annot=True, cmap='Purples', fmt='.2f', cbar=False, ax=axes[0])
axes[0].set_title('SVM - Classification Report', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, svm_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='spring', ax=axes[1], cbar=False)
axes[1].set_title('SVM - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

report = classification_report(y_test, rf_pred, output_dict=True)
df_report = pd.DataFrame(report).transpose().drop('support', axis=1)
sns.heatmap(df_report, annot=True, cmap='Wistia', fmt='.2f', cbar=False, ax=axes[0])
axes[0].set_title('Random Forest - Classification Report', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='autumn', ax=axes[1], cbar=False)
axes[1].set_title('Random Forest - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.show()"""

            elif 'XGBClassifier' in cell.source and 'xgb_model' in cell.source:
                cell.source = """!pip install xgboost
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

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

report = classification_report(y_test, xgb_pred, output_dict=True)
df_report = pd.DataFrame(report).transpose().drop('support', axis=1)
sns.heatmap(df_report, annot=True, cmap='YlOrRd', fmt='.2f', cbar=False, ax=axes[0])
axes[0].set_title(f'XGBoost Report (ROC-AUC: {roc_auc_score(y_test, xgb_prob):.2f})', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, xgb_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='plasma', ax=axes[1], cbar=False)
axes[1].set_title('XGBoost - Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.show()"""

            elif 'results_df.sort_values(by="ROC-AUC"' in cell.source:
                cell.source = """import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

fig, ax = plt.subplots(figsize=(10, 6))
final_df = results_df.sort_values(by='ROC-AUC', ascending=True)

bars = ax.barh(final_df.index, final_df['ROC-AUC'], color='mediumpurple', alpha=0.8, label='ROC-AUC')
bars2 = ax.barh(final_df.index, final_df['F1 Score'], color='lightpink', alpha=0.9, height=0.4, label='F1 Score')

ax.set_title('Final Model Rankings', fontsize=16, fontweight='bold')
ax.set_xlabel('Score')
for bar in bars:
    ax.text(bar.get_width() - 0.05, bar.get_y() + bar.get_height()/2, f'{bar.get_width():.2f}', 
            va='center', ha='center', color='white', fontweight='bold')

ax.legend()
plt.show()

display(results_df.sort_values(by="ROC-AUC", ascending=False))"""

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Notebook perfectly overhauled with stunning charts!")

if __name__ == "__main__":
    main()
