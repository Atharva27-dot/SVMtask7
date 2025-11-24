"""
Task 7: Support Vector Machines (SVM)

This script:
1. Loads the Breast Cancer dataset (binary classification).
2. Trains SVM with linear and RBF kernels.
3. Tunes C and gamma for the RBF kernel using GridSearchCV.
4. Visualizes 2D decision boundaries for both kernels.
5. Prints and saves all key text results to 'svm_results.txt'.
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def plot_decision_boundary(model, X, y, feature_names, title):
    """
    Plot the decision boundary for a 2D dataset.

    Parameters
    ----------
    model : fitted sklearn estimator (e.g., Pipeline with SVC)
    X : ndarray of shape (n_samples, 2)
    y : ndarray of shape (n_samples,)
    feature_names : list of length 2 with feature names
    title : str, plot title
    """
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    # Predict on grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.2)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k")
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main():
    # 1. Load dataset
    data = load_breast_cancer()
    X_full = data.data
    y = data.target
    all_feature_names = data.feature_names

    # Choose two features for 2D visualization
    feature_indices = [0, 1]  # e.g. mean radius, mean texture
    X = X_full[:, feature_indices]
    chosen_feature_names = [all_feature_names[i] for i in feature_indices]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Linear SVM (with scaling)
    linear_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="linear"))
    ])

    linear_pipeline.fit(X_train, y_train)
    y_pred_lin = linear_pipeline.predict(X_test)
    lin_test_acc = accuracy_score(y_test, y_pred_lin)

    # Cross-validation for linear SVM
    lin_cv_scores = cross_val_score(
        linear_pipeline, X, y, cv=5, n_jobs=-1
    )

    # 3. RBF SVM with hyperparameter tuning
    rbf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf"))
    ])

    param_grid = {
        "svc__C": [0.1, 1, 10, 100],
        "svc__gamma": [0.01, 0.1, 1, 10]
    }

    grid_search = GridSearchCV(
        rbf_pipeline,
        param_grid,
        cv=5,
        n_jobs=-1,
        verbose=0
    )

    grid_search.fit(X_train, y_train)
    best_rbf_model = grid_search.best_estimator_

    y_pred_rbf = best_rbf_model.predict(X_test)
    rbf_test_acc = accuracy_score(y_test, y_pred_rbf)

    # Cross-validation for best RBF model
    rbf_cv_scores = cross_val_score(
        best_rbf_model, X, y, cv=5, n_jobs=-1
    )

    # Classification report & confusion matrix for RBF
    cls_report_rbf = classification_report(
        y_test, y_pred_rbf, target_names=data.target_names
    )
    cm_rbf = confusion_matrix(y_test, y_pred_rbf)

    # 4. Visualize decision boundaries
    # Refit models on full data (for smoother, global boundary)
    linear_pipeline.fit(X, y)
    best_rbf_model.fit(X, y)

    plot_decision_boundary(
        linear_pipeline,
        X,
        y,
        chosen_feature_names,
        "Linear SVM Decision Boundary"
    )

    plot_decision_boundary(
        best_rbf_model,
        X,
        y,
        chosen_feature_names,
        "RBF SVM Decision Boundary (Best Hyperparameters)"
    )

    # 5. Build text results and save to file
    results_text = []
    results_text.append("==== SVM RESULTS ON BREAST CANCER DATASET ====\n")

    results_text.append("Features used for 2D visualization:\n")
    results_text.append(f"1. {chosen_feature_names[0]}\n")
    results_text.append(f"2. {chosen_feature_names[1]}\n\n")

    results_text.append("Linear SVM:\n")
    results_text.append(f"- Test accuracy: {lin_test_acc:.4f}\n")
    results_text.append(
        f"- 5-fold CV accuracy: "
        f"mean = {lin_cv_scores.mean():.4f}, "
        f"std = {lin_cv_scores.std():.4f}\n\n"
    )

    results_text.append("RBF SVM (with GridSearchCV):\n")
    results_text.append(f"- Best parameters: {grid_search.best_params_}\n")
    results_text.append(f"- Test accuracy: {rbf_test_acc:.4f}\n")
    results_text.append(
        f"- 5-fold CV accuracy: "
        f"mean = {rbf_cv_scores.mean():.4f}, "
        f"std = {rbf_cv_scores.std():.4f}\n\n"
    )

    results_text.append("Classification report for RBF SVM (test set):\n")
    results_text.append(cls_report_rbf + "\n")

    results_text.append("Confusion matrix for RBF SVM (test set):\n")
    results_text.append(str(cm_rbf) + "\n")

    final_results_str = "".join(results_text)

    # Print to console
    print(final_results_str)

    # Save to text file
    with open("svm_results.txt", "w", encoding="utf-8") as f:
        f.write(final_results_str)

    print("All results have been saved to 'svm_results.txt'.")


if __name__ == "__main__":
    main()
