# hBayesDM Par4

We used `hbayesdm.models.bart_par4` from hBayesDM 1.1.1 with PyStan 2.19.1.1. This directory contains the Stan model, Python wrapper and preprocessor from the installed distribution, together with the upstream Stan licence include and GNU GPL version 3 text. The package notices permit GPL version 3 or later. Install hBayesDM to supply the complete runtime.

The Stan model and preprocessor match the upstream `v1.1.1` sources. The included Python wrapper has SHA-256 `20daa3c7279b3e83f8e3c8d072da0a3327af4bd69a026322414949e62102c7c7`; it is the installed copy used for fitting. The original package is available at [GitHub](https://github.com/CCS-Lab/hBayesDM/tree/v1.1.1) and [PyPI](https://pypi.org/project/hbayesdm/1.1.1/).

Ahn, W.-Y., Haines, N., & Zhang, L. (2017). Revealing neurocomputational mechanisms of reinforcement learning and decision-making with the hBayesDM package. *Computational Psychiatry*, 1, 24–57. https://doi.org/10.1162/CPSY_a_00002

The independent conditional-likelihood implementation and fixed-target model are in `src/models/`. The fitting routine in `src/fitting/par4.py` checks the installed model and wrapper hashes.
