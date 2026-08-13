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

    # Markdown title for second evaluation
    md_header = nbf.v4.new_markdown_cell("# --- SECOND EVALUATION: MODEL TRAINING ---")
    
    cell_encode = """# --- ADDED FOR SECOND EVALUATION ---
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

print("Encoding text categories for Machine Learning...")
# Encode categorical
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    df[col] = df[col].fillna('missing').astype(str)
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

df = df.fillna(0)

print("Splitting data into Training Feature (X) and Target (y)...")
X = df.drop(columns=['isFraud'])
y = df['isFraud']

# 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print("Scaling numeric variables...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Data is now ready for modeling!")"""

    cell_smote = """from imblearn.over_sampling import SMOTE

print(f"Applying SMOTE to handle imbalance...\\nOriginal train shape: {X_train.shape}, fraud count: {int(sum(y_train))}")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"After SMOTE... Balanced train shape: {X_train_res.shape}, fraud count: {int(sum(y_train_res))}")"""

    cell_lr = """from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

print("Training Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_res, y_train_res)
lr_pred = lr_model.predict(X_test)

print("Logistic Regression Results:")
print(classification_report(y_test, lr_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, lr_pred))"""

    cell_nb = """from sklearn.naive_bayes import GaussianNB

print("Training Naive Bayes...")
nb_model = GaussianNB()
nb_model.fit(X_train_res, y_train_res)
nb_pred = nb_model.predict(X_test)

print("Naive Bayes Results:")
print(classification_report(y_test, nb_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, nb_pred))"""

    cell_svm = """from sklearn.svm import SVC

print("Training SVM...")
svm_model = SVC(random_state=42)
svm_model.fit(X_train_res, y_train_res)
svm_pred = svm_model.predict(X_test)

print("SVM Results:")
print(classification_report(y_test, svm_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, svm_pred))"""

    cell_rf = """from sklearn.ensemble import RandomForestClassifier

print("Training Random Forest...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_res, y_train_res)
rf_pred = rf_model.predict(X_test)

print("Random Forest Results:")
print(classification_report(y_test, rf_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))"""

    nb.cells.extend([
        md_header,
        nbf.v4.new_markdown_cell("### 1. Final Preprocessing & Splitting"),
        nbf.v4.new_code_cell(cell_encode),
        nbf.v4.new_markdown_cell("### 2. Handling Class Imbalance (SMOTE)"),
        nbf.v4.new_code_cell(cell_smote),
        nbf.v4.new_markdown_cell("### 3. Logistic Regression"),
        nbf.v4.new_code_cell(cell_lr),
        nbf.v4.new_markdown_cell("### 4. Naive Bayes"),
        nbf.v4.new_code_cell(cell_nb),
        nbf.v4.new_markdown_cell("### 5. SVM"),
        nbf.v4.new_code_cell(cell_svm),
        nbf.v4.new_markdown_cell("### 6. Random Forest"),
        nbf.v4.new_code_cell(cell_rf)
    ])

    with open(notebook_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Cells successfully appended to data_processing_final.ipynb")

if __name__ == "__main__":
    main()
