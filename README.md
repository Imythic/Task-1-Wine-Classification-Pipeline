# Task 1: Multi-Class Benchmark Classification Pipeline (Wine)

A supervised classification pipeline on the scikit-learn **Wine** dataset: 178 wines, 13 chemical measurements, 3 cultivars.

**Notebook:** [wine_classification.ipynb](wine_classification.ipynb). It was run from top to bottom, so all outputs and plots are visible on GitHub.

## What it does

1. Loads the dataset into Pandas and explores it with a Seaborn pairplot
2. Splits it 80/20 (stratified, `random_state=42`) and scales the features with `StandardScaler`, fitted on the training set only
3. Trains `LogisticRegression` and `DecisionTreeClassifier`
4. Benchmarks accuracy, precision, recall and F1, with a full classification report for each model
5. Plots confusion matrix heatmaps and decision boundaries (on 2 PCA components)

## Results (36 test wines)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| **Logistic Regression** | **0.972** | **0.978** | **0.967** | **0.971** |
| Decision Tree | 0.944 | 0.958 | 0.939 | 0.946 |

Logistic Regression misclassifies 1 wine, and the Decision Tree misclassifies 2. With scaled features the cultivars are almost linearly separable. The tree's axis-aligned splits and its tendency to overfit a small training set (142 samples) make it a little worse.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook wine_classification.ipynb
```

The dataset ships with scikit-learn, so nothing needs to be downloaded.
