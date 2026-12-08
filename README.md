Bad Order Classification (LogisticRegression & RandomForest)
Classification workflow on online_store_orders.csv to identify bad orders (order_outcome != "delivered_ok", labeled 1) versus good orders (delivered_ok, labeled 0), including threshold tuning for higher precision.

Workflow Summary
Target & Cleaning: Map non-delivered_ok outcomes to 1, drop duplicate rows, drop IDs (order_id, customer_id) and raw order_outcome, and extract order_hour and order_dayofweek from order_timestamp.

Train/Test Split: Stratified 80/20 split (4,000 train / 1,000 test, ~18.6% bad orders).

Preprocessing (ColumnTransformer fitted on train only): Median imputation for numeric columns; "missing" imputation and one-hot encoding for categorical columns.

Models & Evaluation: Evaluate Logistic Regression (across thresholds 0.50–0.80) and Random Forest using accuracy, precision, recall, ROC-AUC, and confusion matrices.

Usage
Open the .ipynb notebook in Google Colab or VS Code and run the cells sequentially from top to bottom.
