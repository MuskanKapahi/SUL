import json

explanations = {
    "1. Import Libraries": "Setting up the environment by importing necessary Python libraries like Pandas for data manipulation, NumPy for numerical operations, and visualization tools.",
    "2. Loading the Dataset": "Reading the raw transaction dataset into a Pandas DataFrame so that it can be processed and analyzed.",
    "3. Understanding the Dataset": "Displaying basic structural information about the dataset such as the number of rows, columns, and data types to understand the shape of our data.",
    "4. Basic Statistics": "Computing statistical summaries (like mean, min, max, standard deviation) for numerical columns to identify general data distribution and potential anomalies.",
    "5. Missing Values Analysis": "Identifying columns with missing or null values to decide how to handle them, which is crucial for preventing errors during model training.",
    "6. Data Cleaning & Feature Engineering": "Handling missing data and creating new informative features from existing ones to improve the predictive power of our models.",
    "7. Dropping Columns": "Removing irrelevant columns or columns with too many missing values that do not contribute useful information for detecting fraud.",
    "8. Visualisations & Imputation: Before vs After": "Visualizing the distributions of variables before and after filling in missing values (imputation) to ensure the original data distribution is preserved.",
    "9. Covariance": "Analyzing how two numerical variables vary together, helping us understand directional relationships between different features.",
    "10. Correlation": "Measuring the strength and direction of linear relationships between variables to identify redundant features and those highly predictive of fraud.",
    "11. Class Imbalance in Target Variable (`isFraud`)": "Examining the distribution of our target variable to see if fraudulent transactions are severely outnumbered by legitimate ones, which is typical in fraud detection.",
    "12. Handling Outliers": "Identifying and mitigating the effect of extreme, unusual data points that could negatively influence the machine learning algorithms.",
    "13. Final Preprocessing & Splitting": "Scaling numerical features and splitting the data into training sets (for learning) and testing sets (for evaluation on unseen data).",
    "14. Handling Class Imbalance (SMOTE)": "Applying Synthetic Minority Over-sampling Technique (SMOTE) to generate synthetic fraudulent transactions, balancing the dataset so the model doesn't become biased.",
    "15. Logistic Regression": "Training a baseline linear model that predicts the probability of fraud using the logistic function. It is simple, fast, and highly interpretable.",
    "16. Naive Bayes": "Training a probabilistic model based on Bayes' Theorem. It assumes features are independent, making it very fast and often surprisingly effective.",
    "17. SVM": "Training a Support Vector Machine to find the optimal boundary that separates fraudulent transactions from non-fraudulent ones.",
    "18. Random Forest": "Training an ensemble model composed of many decision trees. It reduces overfitting and generally provides excellent predictive performance.",
    "19. Evaluation Visualizations": "Creating visual tools like Confusion Matrices to clearly see where the models are making correct predictions and where they are failing.",
    "20. ROC-AUC Scores & Curve Visualisation": "Plotting the Receiver Operating Characteristic curve to compare how well different models distinguish between the two classes across various threshold levels.",
    "21. Final Results Summary": "Consolidating all evaluation metrics to provide a clear, side-by-side comparison of model performance.",
    "22. XGBoost Evaluation": "Evaluating XGBoost, an advanced and highly optimized gradient boosting algorithm known for achieving state-of-the-art results on tabular data.",
    "23. Final Results Summary": "Presenting the final, consolidated performance table across all deployed models."
}

def add_explanations(filename):
    with open(filename, "r", encoding="utf-8") as f:
        notebook = json.load(f)

    for cell in notebook['cells']:
        if cell['cell_type'] == 'markdown':
            source = cell['source']
            if not source: continue
            
            if isinstance(source, list) and len(source) > 0:
                first_line = source[0].strip()
                if first_line.startswith("### "):
                    heading_text = first_line.replace("### ", "").strip()
                    for key, explanation in explanations.items():
                        if key in heading_text:
                            # Re-write the cell with heading and explanation
                            new_source = [first_line + "\n\n", f"*{explanation}*\n"]
                            cell['source'] = new_source
                            break

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1)
    print(f"Updated {filename} with explanations.")

add_explanations("data_processing_final.ipynb")
