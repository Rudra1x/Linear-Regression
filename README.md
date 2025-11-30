# Comprehensive Analysis of Linear Regression, Gradient Descent, and Regularization

This Jupyter notebook provides a hands-on, in-depth exploration of fundamental regression techniques, including Linear Regression, Gradient Descent (Batch and Stochastic), and Regularization (Lasso and Ridge).

## Table of Contents

1.  [Introduction to Regression Concepts](#introduction-to-regression-concepts)
2.  [Dataset Acquisition and Preprocessing](#dataset-acquisition-and-preprocessing)
3.  [Linear Regression Implementation](#linear-regression-implementation)
4.  [Gradient Descent Implementations](#gradient-descent-implementations)
5.  [Regularization Techniques Implementation](#regularization-techniques-implementation)
6.  [Model Evaluation and Comparative Analysis](#model-evaluation-and-comparative-analysis)
7.  [Visualization of Model Fits](#visualization-of-model-fits)
8.  [Summary and Conclusions](#summary-and-conclusions)

## Overview

This notebook is designed for learners and practitioners to: 

*   **Understand Theoretical Foundations**: Delve into the core concepts, assumptions, and mathematical formulations of linear regression, gradient descent, and regularization.
*   **Implement from Scratch**: Build linear regression and gradient descent algorithms using NumPy to grasp the underlying mechanics.
*   **Utilize Scikit-learn**: Apply industry-standard `scikit-learn` implementations for practical application and comparison.
*   **Explore Real-World Data**: Work with the California Housing dataset to apply these techniques to a practical problem.
*   **Visualize Model Behavior**: Gain insights through visualizations of model fits, convergence paths, and the impact of regularization on coefficients.
*   **Compare Performance**: Evaluate and compare models using key metrics like RMSE and R-squared, discussing the strengths and weaknesses of each approach.

## Key Findings & Conclusions

### Data Analysis Key Findings

*   **Dataset Characteristics**: The California Housing dataset, consisting of 20,640 entries with 9 numerical features and 1 numerical target variable, was used for this analysis. The dataset contained no missing values or categorical features, simplifying initial preprocessing.
*   **Preprocessing**: Features were scaled using `StandardScaler`, and the data was split into 80% training and 20% testing sets.
*   **Linear Regression Consistency**: Both the custom NumPy implementation of Linear Regression (using the Normal Equation) and `scikit-learn`'s `LinearRegression` yielded virtually identical coefficients and intercepts (e.g., intercept of approximately 2.0719) and achieved near-perfect performance with an RMSE of approximately `0.0000` and an R-squared of `1.0000`.
*   **Gradient Descent Convergence**:
    *   **Batch Gradient Descent (BGD)** successfully converged with a learning rate of `0.01` and `1000` epochs, resulting in an RMSE of `0.0435` and an R-squared of `0.9986`.
    *   **Stochastic Gradient Descent (SGD)** initially diverged but achieved stable convergence after adjusting its learning rate to `0.000001` and increasing epochs to `2000`, leading to an RMSE of `0.0098` and an R-squared of `0.9999`.
*   **Regularization Effects**:
    *   **Ridge Regression** (`alpha=0.1`) effectively shrank coefficients towards zero without setting any to exactly zero, maintaining a high predictive performance (RMSE ~`0.0000`, R-squared ~`1.0000`), comparable to basic linear regression.
    *   **Lasso Regression** (`alpha=0.1`) demonstrated its feature selection capability by driving most feature coefficients to zero, retaining one dominant coefficient (approximately `1.056`) and resulting in a slightly lower predictive performance (RMSE `0.0990`, R-squared `0.9925`) due to increased model sparsity.
*   **Model Performance Hierarchy**: For this specific dataset and chosen hyperparameters, models offering exact solutions (Normal Equation/Scikit-learn Linear Regression, and Ridge) performed best, followed closely by SGD, then BGD, and finally Lasso Regression, which traded some predictive accuracy for model simplicity and feature selection.

### Insights and Recommendations

*   **Algorithm Selection Strategy**: For smaller datasets where an exact solution is feasible, the Normal Equation (or `scikit-learn`'s `LinearRegression`) is highly efficient and precise. For larger datasets where computational cost is a concern, gradient descent methods (especially SGD with proper tuning) offer a scalable alternative, achieving comparable performance.
*   **Regularization Tuning for Trade-offs**: The choice between Lasso and Ridge (and their `alpha` values) depends on the modeling goal. If feature selection and model interpretability are paramount, Lasso is preferred, accepting a potential slight drop in predictive power. If handling multicollinearity and coefficient shrinkage without feature elimination is desired, Ridge is a better choice. Further hyperparameter tuning for both regularization techniques would be beneficial to optimize the bias-variance trade-off.

## Usage

To run this notebook, ensure you have the following libraries installed:

*   `numpy`
*   `pandas`
*   `scikit-learn`
*   `matplotlib`

You can install them using pip:

```bash
pip install numpy pandas scikit-learn matplotlib
```

Then, simply open the `.ipynb` file in a Jupyter environment (e.g., Jupyter Lab, Jupyter Notebook, Google Colab) and run the cells sequentially.
