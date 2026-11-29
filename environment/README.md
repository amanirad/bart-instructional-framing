# Software environment

The archived hBayesDM computations used Python 3.8, hBayesDM 1.1.1 and PyStan 2.19.1.1. The real PPC source records NumPy 1.22.4, SciPy 1.10.1 and pandas 1.5.3. These are historical settings for that workstream, not a verified universal lockfile. The lightweight verification tests have a separate environment file. Final fitting environments must be pinned per workstream using the original runtime records.

The portable figure builders and scoring tests were executed with the versions listed in `requirements-verification.txt` (Python 3.13.5). This environment is distinct from the historical sampler environments and does not pin Stan compilation dependencies. Some original graphics were produced with Matplotlib 3.7.3; the archived publication files are retained independently of the new rendering.
