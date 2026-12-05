import hashlib,math,warnings
import numpy as np
import pandas as pd
SEED=20261015
ROW_CAP=10000
FEATURE_CAP=128
CORR_FEATURE_CAP=128
FOLDS=3
BINS=16
SMOOTH=20.0

def sha(data):
    return hashlib.sha256(data).hexdigest()

def finite(value):
    return float(value) if np.isfinite(value) else None

def source_group(dataset, info):
    lower = dataset.lower()
    for prefix in ("forex_", "bng(", "mfeat-", "contaminant-"):
        if lower.startswith(prefix):
            return "family:" + prefix.rstrip("_(-")
    if lower in {"pol", "pol_reg"}:
        return "family:pol"
    if lower in {"dis", "thyroid-dis"}:
        return "family:thyroid_dis"
    if info.get("openml_id") is not None:
        return "openml:" + str(info["openml_id"])
    return "dataset:" + dataset

def categorical_strings(array):
    strings = np.asarray(array).astype(str)
    missing = np.isin(strings, ["nan", "NaN", "", "None", "___null___"])
    return strings, missing

def base_descriptors(benchmark, dataset, task, payload, source):
    info = json.loads(source.read("info.json"))
    run_info = payload["dataset_info"]
    y = source.array("y_train.npy").reshape(-1)
    n_train = len(y)
    rng = np.random.default_rng(SEED ^ int(sha((benchmark + "/" + dataset).encode())[:8], 16))
    rows = np.sort(rng.choice(n_train, min(n_train, ROW_CAP), replace=False))
    numeric = source.array("N_train.npy") if source.exists("N_train.npy") else np.empty((n_train, 0))
    cats = source.array("C_train.npy") if source.exists("C_train.npy") else np.empty((n_train, 0), dtype=str)
    numeric, cats = numeric.reshape(n_train, -1), cats.reshape(n_train, -1)
    n_numeric, n_categorical = numeric.shape[1], cats.shape[1]
    assert numeric.shape[0] == cats.shape[0] == n_train
    n_features = n_numeric + n_categorical
    n_val, n_test = source.shape("y_val.npy")[0], source.shape("y_test.npy")[0]
    diffs = {}
    for key, value in {"n_num_features": n_numeric, "n_cat_features": n_categorical, "train_size": n_train, "val_size": n_val, "test_size": n_test}.items():
        if int(run_info.get(key, value)) != value:
            diffs[key] = {"run": run_info.get(key), "descriptor_source": value}
    raw_task = info.get("task_type")
    if raw_task != task:
        diffs["task_type"] = {"run": task, "descriptor_source": raw_task, "canonical_override": task}
    # Task/class-count metadata corrections are separate from incompatible shapes.
    metadata_match = not any(k != "task_type" for k in diffs)
    record = dict(benchmark=benchmark, dataset=dataset, task=task, source_group=source_group(dataset, run_info),
                  n_train=n_train, n_val=n_val, n_test=n_test, n_features=n_features,
                  n_numeric=n_numeric, n_categorical=n_categorical,
                  categorical_fraction=n_categorical / max(1, n_features), samples_per_feature=n_train / max(1, n_features),
                  class_count=np.nan, majority_class_fraction=np.nan, class_imbalance_ratio=np.nan,
                  target_entropy_normalized=np.nan, numeric_missing_rate=np.nan, categorical_missing_rate=np.nan,
                  numeric_corr_mean_abs=np.nan, numeric_corr_max_abs=np.nan, numeric_corr_fraction_gt_0_8=np.nan,
                  numeric_effective_rank_fraction=np.nan, categorical_cardinality_median=np.nan,
                  categorical_cardinality_max=np.nan, numeric_abs_skew_median=np.nan, numeric_tail_fraction=np.nan,
                  feature_rows_used=len(rows), numeric_features_used=0, source_kind=source.kind,
                  metadata_match=metadata_match, source_task_corrected=raw_task != task,
                  campaign_task_repaired=bool(run_info.get("tb1_task_type_repair")),
                  source_class_count_mismatch=False)
    if task != "regression":
        _, counts = np.unique(y.astype(str), return_counts=True)
        probabilities = counts / counts.sum()
        reported_classes = info.get("n_classes", info.get("num_classes"))
        if reported_classes is not None and int(reported_classes) != len(counts):
            record["source_class_count_mismatch"] = True
            diffs["n_classes"] = {"descriptor_source": reported_classes, "observed_train_classes": len(counts), "run": run_info.get("n_classes")}
        record.update(class_count=len(counts), majority_class_fraction=float(probabilities.max()),
                      class_imbalance_ratio=float(counts.max() / counts.min()),
                      target_entropy_normalized=float(-(probabilities * np.log(probabilities)).sum() / np.log(len(counts))) if len(counts) > 1 else 0.0)
    if n_numeric:
        col_indices = np.sort(rng.choice(n_numeric, min(n_numeric, CORR_FEATURE_CAP), replace=False))
        values = np.asarray(numeric[rows][:, col_indices], dtype=np.float64)
        valid = np.isfinite(values)
        record["numeric_missing_rate"] = float((~valid).mean())
        values[~valid] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            medians = np.nanmedian(values, axis=0)
        values = np.where(np.isfinite(values), values, np.nan_to_num(medians, nan=0))
        centered = values - values.mean(axis=0)
        scale = np.sqrt((centered ** 2).mean(axis=0))
        good = scale > 1e-12
        record["numeric_features_used"] = len(col_indices)
        if good.any():
            standardized = centered[:, good] / scale[good]
            skew = np.abs((standardized ** 3).mean(axis=0))
            record["numeric_abs_skew_median"] = float(np.median(skew))
            record["numeric_tail_fraction"] = float((np.abs(standardized) > 3).mean())
            corr = np.clip(standardized.T @ standardized / len(rows), -1, 1)
            record["numeric_effective_rank_fraction"] = float(len(corr) / (corr ** 2).sum())
            if len(corr) > 1:
                upper = np.abs(corr[np.triu_indices(len(corr), 1)])
                record.update(numeric_corr_mean_abs=float(upper.mean()), numeric_corr_max_abs=float(upper.max()), numeric_corr_fraction_gt_0_8=float((upper > .8).mean()))
    if n_categorical:
        strings, missing = categorical_strings(cats[rows])
        record["categorical_missing_rate"] = float(missing.mean())
        cardinalities = [len(np.unique(strings[~missing[:, j], j])) for j in range(n_categorical)]
        record["categorical_cardinality_median"] = float(np.median(cardinalities))
        record["categorical_cardinality_max"] = int(max(cardinalities))
    return record, dict(info=info, run_info=run_info, metadata_differences=diffs,
                        feature_row_indices_sha256=sha(rows.astype("<i8").tobytes())), (numeric[rows], cats[rows], y[rows], rng)

def signal_descriptors(benchmark, dataset, task, numeric, cats, y, rng):
    """Three-fold train-only univariate binned predictive-loss reduction."""
    n, p = len(y), numeric.shape[1] + cats.shape[1]
    selected = np.sort(rng.choice(p, min(p, FEATURE_CAP), replace=False))
    fold_ids = np.empty(n, dtype=int)
    if task == "regression":
        fold_ids[rng.permutation(n)] = np.arange(n) % FOLDS
        target = y.astype(float)
        k = None
    else:
        _, target = np.unique(y.astype(str), return_inverse=True)
        k = int(target.max()) + 1
        for label in range(k):
            indices = np.flatnonzero(target == label)
            fold_ids[rng.permutation(indices)] = np.arange(len(indices)) % FOLDS
    columns = []
    for index in selected:
        is_num = index < numeric.shape[1]
        if is_num:
            col = np.asarray(numeric[:, index], dtype=float)
            name, kind = "N" + str(index), "numeric"
        else:
            index_cat = index - numeric.shape[1]
            strings, missing = categorical_strings(cats[:, index_cat])
            strings[missing] = "___null___"
            _, col = np.unique(strings, return_inverse=True)
            name, kind = "C" + str(index_cat), "categorical"
        feature_loss, baseline_loss, total = 0.0, 0.0, 0
        for fold in range(FOLDS):
            fit, hold = fold_ids != fold, fold_ids == fold
            if not hold.any() or not fit.any():
                continue
            yf, yh = target[fit], target[hold]
            if is_num:
                finite_fit = col[fit][np.isfinite(col[fit])]
                edges = np.unique(np.quantile(finite_fit, np.arange(1, BINS) / BINS)) if len(finite_fit) else np.array([])
                bins = np.searchsorted(edges, col, side="right")
                bins[~np.isfinite(col)] = len(edges) + 1
                n_bins = len(edges) + 2
            else:
                bins, n_bins = col, int(col.max()) + 1
            bf, bh = bins[fit], bins[hold]
            counts = np.bincount(bf, minlength=n_bins)
            if k is None:
                prior = yf.mean()
                sums = np.bincount(bf, weights=yf, minlength=n_bins)
                predictions = (sums[bh] + SMOOTH * prior) / (counts[bh] + SMOOTH)
                baseline_loss += float(((yh - prior) ** 2).sum())
                feature_loss += float(((yh - predictions) ** 2).sum())
            else:
                prior = (np.bincount(yf, minlength=k) + .5) / (len(yf) + .5 * k)
                joint = np.bincount(bf * k + yf, minlength=n_bins * k).reshape(n_bins, k)
                prob = (joint[bh, yh] + SMOOTH * prior[yh]) / (counts[bh] + SMOOTH)
                baseline_loss -= float(np.log(prior[yh]).sum())
                feature_loss -= float(np.log(np.maximum(prob, 1e-15)).sum())
            total += int(hold.sum())
        score = (baseline_loss - feature_loss) / baseline_loss if baseline_loss > 0 else np.nan
        columns.append(dict(benchmark=benchmark, dataset=dataset, feature=name, type=kind,
                            oof_loss_reduction=score, n_rows=total, folds=FOLDS,
                            metric="relative_MSE_reduction" if k is None else "relative_logloss_reduction"))
    scores = np.array([c["oof_loss_reduction"] for c in columns])
    positive = np.maximum(np.nan_to_num(scores), 0)
    total_signal, max_signal = positive.sum(), positive.max(initial=0)
    if total_signal > 0:
        weights = positive / total_signal
        # Normalize by measured features, not unmeasured raw dimensions.
        q = len(positive)
        concentration = ((weights ** 2).sum() - 1 / q) / (1 - 1 / q) if q > 1 else 1.0
        top_share = np.sort(weights)[-max(1, math.ceil(q / 4)):].sum()
    else:
        concentration, top_share = np.nan, np.nan
    result = dict(signal_positive_fraction=float((scores > 0).mean()), signal_total_positive=float(total_signal),
                  signal_max_positive=float(max_signal), signal_concentration=float(concentration),
                  signal_top_quarter_share=float(top_share), signal_weak=bool(max_signal < .01),
                  signal_rows_used=n, signal_features_used=len(selected))
    return result, columns
