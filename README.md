# House Prices: Advanced Regression Techniques

A regression project aimed at predicting residential real estate prices based on 79 explanatory variables describing almost every aspect of homes in Ames, Iowa.

### Project Workflow:
* **Automation**: Leveraged `select_dtypes` for automated numerical feature selection to streamline the pipeline.
* **Data Cleaning**: Developed a strategy for handling null values using median imputation to prevent data leakage.
* **Algorithm**: Deployed **CatBoostRegressor** with fine-tuned iterations and tree depth.

### Key Findings:
* **Mean Absolute Error (MAE)**: Achieved a competitive error rate of **$16,700**.
* **Feature Importance**: Discovered that Overall Quality (`OverallQual`) has a 1.5x higher impact on price compared to Living Area (`GrLivArea`).
