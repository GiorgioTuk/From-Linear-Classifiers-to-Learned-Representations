"""Homework: From Linear Classifiers to Learned Representations.

Modules (main.py at the project root runs them all):
    config               every fixed choice of the assignment (grids, learning rates, seeds, budget)
    data                 loading, format checks, training-only standardization, feature maps
    metrics              sigmoid, cross-entropy and classification error
    logistic_regression  logistic regression, NumPy only, full-batch gradient descent
    neural_network       one-hidden-layer ReLU network, NumPy only, full-batch gradient descent
    svm_model            linear soft-margin SVM baseline (scikit-learn SVC)
    training             shared training loop, diagnostics, model selection rules
    checks               implementation checks (Section 4)
    evaluation           Experiment C: test evaluation of the frozen models, results table
    plots                report figures
    console              progress bar and readable console summary (presentation only)
"""
