# hBayesDM Par4

We used `hbayesdm.models.bart_par4` from the Python distribution of hBayesDM 1.1.1, with PyStan 2.19.1.1. The Stan file, Python wrapper and preprocessor in this directory are the files archived from the installed package. They are provided for inspection and retain their original code and licensing. They are not an independent implementation or a replacement for installing hBayesDM. The original library supplies the remaining runtime dependencies.

The Stan source and preprocessor match the upstream `v1.1.1` Git blobs (`2049a20060e1b720bf9125a4d89d6c70fa885f63` and `3ccb56342c6327c6b38aabdc379fdfe3704aa01d`). The archived Python wrapper has SHA-256 `20daa3c7279b3e83f8e3c8d072da0a3327af4bd69a026322414949e62102c7c7`; its byte length differs by one from the tagged GitHub file. We retain the installed copy used in the analyses rather than substituting the repository copy. The include `pre/license.stan` is from the upstream tag. The accompanying LICENSE is the complete GNU GPL version 3 text; the package notices permit version 3 or later. The original package is available at https://github.com/CCS-Lab/hBayesDM/tree/v1.1.1 and https://pypi.org/project/hbayesdm/1.1.1/.

Ahn, W.-Y., Haines, N., & Zhang, L. (2017). Revealing neurocomputational mechanisms of reinforcement learning and decision-making with the hBayesDM package. *Computational Psychiatry*, 1, 24–57. https://doi.org/10.1162/CPSY_a_00002

Our independent Par4 likelihood, fixed-target model and analysis code are maintained separately. The official Stan model is unchanged. A new fit should use the installed package; `src/fitting/par4.py` checks the model and wrapper hashes before sampling. The saved study results are available without running MCMC.
