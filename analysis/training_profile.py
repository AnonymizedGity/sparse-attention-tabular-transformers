import numpy as np
import pandas as pd
from .descriptors import SEED,sha
from .shapes import numeric_shape

def training_profile(b, d, source):
    sizes = {s: source.shape(f'y_{s}.npy')[0] for s in ('train', 'val', 'test')}
    rng = np.random.default_rng(SEED ^ int(sha(('distribution/' + b + '/' + d).encode())[:8], 16))
    ids = np.sort(rng.choice(sizes['train'], min(sizes['train'], 10000), replace=False))
    # Preserve the original RNG stream; read only split headers, not held-out values.
    for s in ('val', 'test'):
        rng.choice(sizes[s], min(sizes[s], 5000), replace=False)
    numeric = source.array('N_train.npy').reshape(sizes['train'], -1) if source.exists('N_train.npy') else np.empty((sizes['train'], 0))
    ncat = source.shape('C_train.npy')[1] if source.exists('C_train.npy') else 0
    selected = np.sort(rng.choice(numeric.shape[1] + ncat, min(numeric.shape[1] + ncat, 128), replace=False))
    cols = selected[selected < numeric.shape[1]]
    x = np.asarray(numeric[ids][:, cols], dtype=float)
    shapes = [numeric_shape(col)[0] for col in x.T]
    out = dict(numeric_abs_skew_median=np.nan, numeric_zero_mass_mean=np.nan, numeric_spearman_mean_abs=np.nan)
    if len(shapes):
        skew = np.array([abs(s.get('skew', np.nan)) for s in shapes])
        zero = np.array([s.get('zero_mass', np.nan) for s in shapes])
        out['numeric_abs_skew_median'] = float(np.nanmedian(skew))
        out['numeric_zero_mass_mean'] = float(np.nanmean(zero))
        x[~np.isfinite(x)] = np.nan
        means = np.nanmean(x, axis=0)
        x = np.where(np.isfinite(x), x, np.nan_to_num(means, nan=0))
        x = x[:, x.std(axis=0) > 1e-12]
        if x.shape[1] > 1:
            ranked = pd.DataFrame(x).rank(method='average').to_numpy()
            c = np.corrcoef(ranked, rowvar=False)
            out['numeric_spearman_mean_abs'] = float(np.abs(c[np.triu_indices(x.shape[1], 1)]).mean())
    return out
