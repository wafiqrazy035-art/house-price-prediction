# House Prices - Advanced Regression Techniques

A complete machine learning project predicting house sale prices using the Ames Housing dataset, submitted to the Kaggle competition. This project demonstrates regression skills: handling 80+ features, advanced preprocessing, log transformation, and regularized linear models.

## 🎯 Final Result

| Submission | Model | CV RMSE | Public Score |
|------------|-------|---------|--------------|
| v1 | **Lasso Regression (alpha=0.0005)** | 0.1191 | **0.13349** |

**Best Model**: Lasso Regression — outperformed XGBoost and Ridge on this high-dimensional dataset.

## 🔍 Key Insights from EDA

1. **Right-skewed target**: SalePrice skewness 1.88 → 0.12 after log transformation
2. **Top predictors** (correlation with SalePrice):
   - OverallQual (0.79) - Overall quality rating
   - GrLivArea (0.71) - Living area square feet
   - GarageCars (0.64) - Garage capacity
   - TotalBsmtSF (0.61) - Basement size
3. **Multicollinearity detected**: GarageCars vs GarageArea (0.88), 1stFlrSF vs TotalBsmtSF (0.82)
4. **Outliers identified**: 2 houses with very large GrLivArea but low SalePrice (Id 524, 1299)
5. **Semantic missing values**: PoolQC (99.5% missing) means "No Pool", not data loss

## 💡 Key Lessons Learned

### 1. Domain knowledge for missing values

Generic imputation (median, mode) is wrong when missing has meaning. PoolQC=NA means "No Pool" — fill with "None", not median.

### 2. Log transformation is essential for regression

Right-skewed targets require log transformation to give equal weight to errors across price ranges. Kaggle uses RMSE on log target as the official metric.

### 3. Regularized linear models excel on high-dim small datasets

With 1,458 rows and 301 features after one-hot encoding, Lasso (L1) outperformed XGBoost. Lasso's automatic feature selection handles redundancy better than tree-based models on small data.

### 4. Outlier removal improves linear models significantly

Removing 2 outliers (~0.14% of data) improved CV RMSE from baseline. Visual EDA was crucial to identify them.

## 🛠️ Tech Stack

- **Python 3.12**
- **scikit-learn** — Lasso, Ridge, KFold cross-validation
- **XGBoost** — gradient boosting
- **pandas, numpy** — data manipulation
- **matplotlib, seaborn** — visualization
- **scipy.stats** — skewness analysis

## 📁 Project Structure

house-price-prediction/
├── house_price_prediction.ipynb    # Main notebook
├── train.csv                       # Training data (1,460 houses)
├── test.csv                        # Test data (1,459 houses)
├── sample_submission.csv           # Submission format
├── data_description.txt            # Feature explanations
├── submission.csv                  # Final predictions (Kaggle 0.13349)
├── README.md                       # This file
├── requirements.txt                # Dependencies
└── venv/                           # Virtual environment (gitignored)

## 🚀 How to Run

1. **Clone this repository:**
```bash
git clone https://github.com/wafiqrazy035-art/house-price-prediction.git
cd house-price-prediction
```

2. **Create virtual environment:**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
source venv/bin/activate     # Mac/Linux
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download dataset from Kaggle:**
Join the [House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), download the data, and place CSV files in project root.

5. **Run the notebook:**
```bash
jupyter notebook house_price_prediction.ipynb
```

## 📊 Pipeline Overview

1. **Load Data** — 1,460 train + 1,459 test, 81 columns
2. **EDA** — Distribution, missing values, correlations, outliers
3. **Preprocessing**:
   - Combine train+test for consistent transformations
   - Handle 34 missing value columns with semantic-aware imputation
   - Outlier removal (2 anomalous high-area houses)
4. **Feature Engineering**:
   - Log transform 21 skewed features
   - One-hot encode 43 categorical features (79 → 301 columns)
5. **Modeling** — Compare Ridge, Lasso, XGBoost with 5-fold CV
6. **Submit** — Best model (Lasso) achieves Kaggle public score 0.13349

## 🎓 Skills Demonstrated

- ✅ End-to-end regression ML pipeline
- ✅ Domain-aware data cleaning (semantic missing values)
- ✅ Distribution analysis (skewness, log transformation)
- ✅ Outlier detection and removal
- ✅ One-hot encoding for high-cardinality features
- ✅ Regularized linear models (Lasso, Ridge)
- ✅ XGBoost gradient boosting
- ✅ Cross-validation with regression metrics (RMSE)
- ✅ Multicollinearity awareness
- ✅ Kaggle submission workflow

## 🔮 Future Improvements

- [ ] Ensemble (Lasso + Ridge + XGBoost weighted average)
- [ ] More feature engineering (interaction features, polynomial)
- [ ] Try LightGBM and CatBoost
- [ ] Hyperparameter tuning with Optuna
- [ ] Stacking with meta-learner
- [ ] Investigate other outlier candidates

## 👤 Author

**Wafiq Razy** — Aspiring ML Engineer

GitHub: [@wafiqrazy035-art](https://github.com/wafiqrazy035-art)

## 📜 License

MIT License — Feel free to use this code for learning.

---

⭐ If you find this helpful, please star the repo!