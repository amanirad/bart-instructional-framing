# Software environment

Use separate Python environments for model fitting and the analysis and figure scripts.

| Task | Environment |
| --- | --- |
| Original hBayesDM fitting | Python 3.8, hBayesDM 1.1.1, PyStan 2.19.1.1 |
| Original real-data predictive calculations | NumPy 1.22.4, SciPy 1.10.1, pandas 1.5.3 |
| Verification and figure scripts | Python 3.13.5; [requirements-verification.txt](requirements-verification.txt) |

The fitting dependencies are listed in [requirements-fitting.txt](requirements-fitting.txt). PyStan 2 also requires a compatible compiler. Some publication figures were produced with Matplotlib 3.7.3.

See the [fitting guide](../analyses/model_fitting.md) and [analysis guide](../analyses/README.md) for commands.
