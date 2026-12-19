# Predicting ICO Success with Machine Learning

Classification project that predicts whether an Initial Coin Offering (ICO) will reach its fundraising goal. Completed as assessed coursework for *Machine Learning in Practice* (MSc, Leeds University Business School).

## Business question
ICOs are largely unregulated and speculative. Can project data help an investor tell which offerings are likely to succeed?

## Data
- More than 2,000 ICO projects, with a binary target (success: Yes or No).
- Imbalanced: about 67% of projects are labelled "No". Over 80% of records use the Ethereum platform.
- Cleaning steps: dropped the ID column, fixed inconsistent spellings, removed redundant date columns, handled missing values. Profiling used `ydata_profiling`.

## Method
1. Exploratory analysis and correlation checks.
2. Five classifiers compared: K-nearest neighbours, Support Vector Machine, Decision Tree, Random Forest, AdaBoost.
3. Stratified k-fold cross-validation, because plain k-fold is unreliable on imbalanced data.
4. Hyperparameter tuning, then evaluation on unseen data using accuracy, precision, recall, F1 and AUC.

## Key results (tuned models, unseen data)
| Goal | Best model | Evidence |
|---|---|---|
| Miss fewer successful projects | Support Vector Machine | Highest recall (66.53%), AUC 0.71 |
| Avoid backing failures | AdaBoost | Highest precision (63.33%), recall 40.25% |
| Balance both errors | Random Forest | Highest F1 (57.79%), AUC 0.70 |

**Takeaway:** the right model depends on the cost of each error. Random Forest gives the best balance. The dataset misses factors such as idea quality and market acceptance, which limits accuracy.

## Repository contents
- `201538996.pdf`: full written report.
- [Add the notebook or code here, for example `ico_model.ipynb`.]

## Tools
Python, pandas, scikit-learn, ydata_profiling.
