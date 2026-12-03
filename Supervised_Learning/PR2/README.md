# 🏠 Robust Regression Engine

**Supervised Learning Project – House Price Prediction**
Red & White Skill Education | Duration: 6 Hours

## 📌 Project Overview
A real-estate analytics company needs a house-price model that does not overfit and gives stable predictions.
This project builds a robust regression pipeline that applies **regularization**, uses proper **cross-validation**,
compares **linear vs non-linear** regressors and selects the best model using validation performance.

## 🎯 Objectives
- Control overfitting with Ridge (L2) and Lasso (L1) regularization
- Compare K-Fold, Stratified K-Fold, Leave-One-Out and Time Series cross-validation
- Compare Decision Tree, Random Forest and Support Vector Regression
- Evaluate with MSE, MAE, RMSE and R², and pick the best model
- Deploy the final model in a Streamlit app

## 🗂️ Repository Structure
| File | Description |
|------|-------------|
| `Robust_Regression_Engine.ipynb` | Complete notebook (Part B to Part H) |
| `app.py` | Streamlit web app (price prediction + model comparison) |
| `model.joblib` | Saved final model (created by the notebook) |
| `Advanced_Regression_HousePrice_Dataset_3800.csv` | Dataset (3,800 houses) |
| `Theory_Concepts.pdf` | Part A theory answers and definitions |
| `requirements.txt` | Python libraries |
| `screenshots/` | Notebook and app screenshots |

## 🛠️ Methodology
1. **Data preparation** – target = `house_price_inr`; `property_id` dropped, `sale_date` converted to a numeric `sale_year` feature; 80/20 train-test split; median/most-frequent imputation, One-Hot encoding, StandardScaler (only for Ridge, Lasso, SVR).
2. **Regularized models** – Ridge and Lasso, α tuned with GridSearchCV (5-fold).
3. **Cross-validation strategies** – K-Fold, Stratified K-Fold (binned target), LOOCV, Time Series Split.
4. **Tree models** – Decision Tree (max_depth, min_samples_leaf tuned) and Random Forest.
5. **SVR** – Linear and RBF kernels, tuned C, γ, ε.
6. **Evaluation** – MSE, MAE, RMSE, R²; over/underfitting check for every model.
7. **Final report** – best model, regularization impact, CV role, linear vs non-linear, business interpretation.

All preprocessing is inside a scikit-learn `Pipeline`, so there is **no data leakage** during cross-validation.

## 🎥 Video Explanation
👉 **[https://drive.google.com/file/d/11gRsXpyQWguBtl_oAuXiPRgn5516Siy7/view?usp=sharing]**

## 📈 Results
See the comparison table in Part G of the notebook. The model with the lowest cross-validated RMSE is chosen as the final model and confirmed on the unseen test set.

## 👤 Author
**[ajay sosa]** – Red & White Skill Education
