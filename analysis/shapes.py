import numpy as np

def entropy(counts):
    counts = np.asarray(counts, float)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())

def numeric_shape(values):
    raw = np.asarray(values, float)
    x = raw[np.isfinite(raw)]
    if not len(x):
        return dict(missing_fraction=1.0), np.array([])
    unique, counts = np.unique(x, return_counts=True)
    q1, med, q3 = np.quantile(x, [.25, .5, .75])
    iqr, mad = q3 - q1, np.median(np.abs(x - med))
    mean, std = x.mean(), x.std()
    standardized = (x - mean) / std if std > 0 else np.zeros_like(x)
    # Equal-width histogram entropy responds to skew/discreteness; unlike the
    # quantile histogram below it is not forced toward uniform occupancy.
    equal_counts = np.histogram(x, bins=16)[0] if len(unique) > 1 else np.array([len(x)] + [0] * 15)
    result = dict(n_unique=len(unique), unique_fraction=len(unique) / len(x),
                  missing_fraction=float(1 - len(x) / len(raw)), zero_mass=float((x == 0).mean()),
                  modal_mass=float(counts.max() / len(x)), low_cardinality=len(unique) <= 10,
                  binary=len(unique) == 2, integerlike=bool(np.isclose(x, np.rint(x), atol=1e-8, rtol=0).mean() >= .999),
                  mean=float(mean), std=float(std), minimum=float(x.min()), maximum=float(x.max()),
                  skew=float(np.mean(standardized ** 3)), excess_kurtosis=float(np.mean(standardized ** 4) - 3) if std > 0 else np.nan,
                  iqr=float(iqr), mad=float(mad), iqr_zero=bool(iqr == 0), mad_zero=bool(mad == 0),
                  iqr_tail_fraction=float(((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)).mean()),
                  mad_tail_fraction=float((np.abs(x - med) > 6 * 1.4826 * mad).mean()),
                  z_tail_fraction=float((np.abs(standardized) > 3).mean()),
                  bin_entropy_normalized=entropy(equal_counts) / np.log(16))
    edges = np.unique(np.quantile(x, np.arange(1, 10) / 10))
    return result, edges
