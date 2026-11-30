| Dataset | Model | Selected | Train err. (%) | Val. err. (%) | Test err. (%) | Test CE | Train time (s) |
|---|---|---|---:|---:|---:|---:|---:|
| linear | Logistic regression | λ=0.01 | 0.00 | 0.00 | 0.00 | 0.1030 | 0.16 |
| linear | ReLU network | h=2, λ=0.001 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0219 ± 0.0083 | 0.31 |
| linear | Linear SVM | C=0.1 | 0.00 | 0.00 | 0.00 |  | 0.01 |
| xor | Logistic regression | λ=0.01 | 48.30 | 47.70 | 48.10 | 0.6929 | 0.18 |
| xor | Logistic regression, phi_xor | λ=0.01 | 10.88 | 10.65 | 10.90 | 0.3804 | 0.18 |
| xor | ReLU network | h=16, λ=0.001 | 10.88 ± 0.02 | 10.77 ± 0.08 | 10.83 ± 0.06 | 0.3574 ± 0.0024 | 0.65 |
| xor | Linear SVM | C=0.1 | 48.55 | 48.15 | 48.10 |  | 0.28 |
| circles | Logistic regression | λ=0.01 | 49.13 | 49.60 | 49.90 | 0.6931 | 0.13 |
| circles | Logistic regression, phi_circles | λ=0.001 | 5.18 | 5.10 | 4.50 | 0.2353 | 0.16 |
| circles | ReLU network | h=16, λ=0.001 | 5.13 ± 0.01 | 5.05 ± 0.00 | 4.50 ± 0.00 | 0.2433 ± 0.0006 | 0.65 |
| circles | Linear SVM | C=0.1 | 49.13 | 49.60 | 49.90 |  | 0.23 |

Values are classification errors (not accuracies). Network: mean ± sample standard deviation (ddof=1) over seeds 0, 1, 2 of the selected configuration. Test CE is the unregularized mean binary cross-entropy; the SVM gives scores, not probabilities, so it has none. Training time: hand-written models include the diagnostic evaluations (every 10 updates); the SVM time is libsvm's fit and is not comparable with the gradient-descent loops.
