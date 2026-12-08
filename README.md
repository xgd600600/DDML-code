# DDML: Disentangled Double Machine Learning

## Introduction

DDML is a causal effect estimation framework that integrates disentangled representation learning with double machine learning (DML).
It learns distinct representations of confounding, treatment-related, and outcome-related information to facilitate causal effect estimation.

The implementation supports both binary and continuous treatments.

## Data Structure and Inputs

DDML requires three NumPy arrays as inputs:

| Variable | Shape | Description |
|----------|-------|-------------|
| `X` | `(n, d)` | Observed covariates |
| `T` | `(n,)` | Treatment variable |
| `Y` | `(n,)` | Observed outcome |

Here, `n` denotes the number of samples, and `d` denotes the number
of covariates.

- `X`: A numerical feature matrix.
- `T`: A binary (0 or 1) or continuous treatment vector.
- `Y`: A numerical outcome vector.

All input arrays must contain the same samples in the same order.
Prior knowledge of the true confounders or treatment effect is not required.

## Output

DDML outputs a scalar estimate of the causal effect.

```python
model.fit(X, T, Y)
tau_hat = model.tau_
```

Here, `tau_hat` denotes the estimated constant treatment effect.

## Requirements

- Python 3
- NumPy
- PyTorch
- Scikit-learn
- tqdm

## Citation

If you find our work useful in your research, please cite our paper:

Xiang, G., Liu, L., Yu, K., Wang, X., and Li, J. Disentangled Double Machine Learning for Accurate Causal Effect Estimation. (AAAI'27).

