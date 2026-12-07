# Task 03 – Features and Hyperparameter Tuning

## Project overview
This project improves a Logistic Regression classifier using feature engineering and hyperparameter tuning. It meets the project brief by creating two engineered features, evaluating with stratified 5-fold cross-validation, tuning a model setting with `GridSearchCV`, and reporting before-and-after cross-validation scores.

## Dataset
The notebook uses the Wine recognition dataset that is built into scikit-learn. It has 178 samples, 13 original numerical input features, and 3 target classes. **You do not need to download a separate CSV file.** The notebook loads it with `load_wine(as_frame=True)`.

## What was done
1. Loaded and inspected the Wine dataset.
2. Built a baseline Logistic Regression pipeline with `StandardScaler`.
3. Measured baseline accuracy using stratified 5-fold cross-validation.
4. Added two engineered features:
   - `flavonoid_to_nonflavonoid_ratio`
   - `color_intensity_per_alcohol`
5. Used `GridSearchCV` with the same 5-fold cross-validation strategy to tune Logistic Regression's `C` parameter.
6. Compared the baseline and tuned model using mean cross-validation accuracy.

## Results
The executed notebook contains the actual fold scores and the comparison table. In the environment used to prepare this project, the baseline mean 5-fold CV accuracy was **98.33%**, and the tuned model mean 5-fold CV accuracy was **98.87%**. Re-run the notebook to reproduce the results in your own environment.

The tuned score is a model-selection cross-validation estimate. Because the best hyperparameter is selected using these folds, it can be slightly optimistic; the notebook notes this limitation.

## How to run
### Google Colab
1. Upload `Task_03_Features_Tuning.ipynb` to Google Drive, or open it from the GitHub repository.
2. Open it with Google Colab.
3. Choose **Runtime → Run all**.
4. No dataset upload is required.

### Local Jupyter environment
```bash
pip install -r requirements.txt
jupyter notebook Task_03_Features_Tuning.ipynb
```
Then run all cells from top to bottom.

## Files
- `Task_03_Features_Tuning.ipynb` – executed notebook with code and outputs.
- `README.md` – project description, methods, results, and run instructions.
- `requirements.txt` – Python package dependencies.
