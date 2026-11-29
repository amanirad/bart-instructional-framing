# Software environment

The hBayesDM fits used Python 3.8, hBayesDM 1.1.1 and PyStan 2.19.1.1. The real posterior predictive calculations used NumPy 1.22.4, SciPy 1.10.1 and pandas 1.5.3. The fitting environment requires the remaining sampler and compiler dependencies from the relevant runtime records.

The verification tests and portable figure builders use the versions in `requirements-verification.txt` with Python 3.13.5. Some publication graphics were produced with Matplotlib 3.7.3. Use separate environments for the verification commands and the original fitting toolchain.
