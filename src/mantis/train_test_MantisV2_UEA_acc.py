import argparse
import csv
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, TensorDataset

CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from data_reader import DataReader
from data_reader.reading_utils.loading_utils import get_data_and_label_from_ts_file, get_label_dict
from data_reader.reading_utils.preprocessing_utils import set_nan_to_zero
from mantis.architecture import MantisV2


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _is_cuda_device(device: str) -> bool:
    return torch.cuda.is_available() and torch.device(device).type == "cuda"


def _now_ms(device: str) -> float:
    if _is_cuda_device(device):
        torch.cuda.synchronize(device)
    return time.perf_counter() * 1000.0


def _ensure_parent_dir(path_str: str) -> None:
    path = Path(path_str)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def _append_jsonl_record(path_str: str, record: dict) -> None:
    _ensure_parent_dir(path_str)
    with open(path_str, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _save_records_csv(path_str: str, records: list) -> None:
    if not records:
        return
    _ensure_parent_dir(path_str)
    fieldnames = [
        "dataset",
        "suite",
        "classifier",
        "seed",
        "acc",
        "n_train",
        "n_test",
        "n_classes",
        "feature_dim",
        "encoder_train_ms",
        "encoder_test_ms",
        "classifier_fit_ms",
        "classifier_predict_ms",
        "end_to_end_ms",
    ]
    with open(path_str, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _log_progress(logger, msg: str) -> None:
    print(msg, flush=True)
    logger.info(msg)


def _build_classifier(classifier: str, seed: int, rf_n_estimators: int = 100):
    if classifier == "logreg":
        return LogisticRegression(penalty="l2", random_state=seed, max_iter=2000)
    if classifier == "logreg_scaled":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    if classifier == "rf":
        return RandomForestClassifier(n_estimators=rf_n_estimators, random_state=seed, n_jobs=-1)
    if classifier == "svm":
        return LinearSVC(random_state=seed, max_iter=2000)
    if classifier == "svm2":
        return SVC(C=1000, gamma="scale")
    if classifier == "knn":
        return KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
    if classifier == "nc":
        return NearestCentroid()
    raise ValueError(f"Unknown classifier: {classifier}")




def _remap_labels(y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    classes = np.unique(y_train)
    cls_to_id = {c: i for i, c in enumerate(classes.tolist())}
    missing = sorted(set(np.unique(y_test).tolist()) - set(classes.tolist()))
    if missing:
        raise ValueError(f"Test labels contain unseen classes: {missing}")
    y_train_m = np.asarray([cls_to_id[c] for c in y_train], dtype=np.int64)
    y_test_m = np.asarray([cls_to_id[c] for c in y_test], dtype=np.int64)
    return y_train_m, y_test_m, int(classes.shape[0])


def _resize_timeseries(X: np.ndarray, target_len: int | None) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if target_len is None:
        return X
    X_tensor = torch.tensor(X, dtype=torch.float)
    X_tensor = torch.nn.functional.interpolate(X_tensor, size=int(target_len), mode="linear", align_corners=False)
    return X_tensor.numpy()


def _read_ts_file(path: Path, target_len: int | None) -> tuple[np.ndarray, np.ndarray]:
    label_dict = get_label_dict(str(path))
    X, y = get_data_and_label_from_ts_file(str(path), label_dict)
    X = set_nan_to_zero(X)
    X = _resize_timeseries(X, target_len)
    return X, y


def _discover_ts_pairs(root_path: str) -> list[dict]:
    root = Path(root_path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Benchmark root not found: {root}")

    entries = []
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for train_path in sorted(ds_dir.glob("*_TRAIN.ts")):
            prefix = train_path.name[: -len("_TRAIN.ts")]
            test_path = ds_dir / f"{prefix}_TEST.ts"
            if not test_path.is_file():
                continue
            display_name = ds_dir.name if prefix == ds_dir.name else f"{ds_dir.name}/{prefix}"
            entries.append(
                {
                    "dataset": display_name,
                    "train_path": train_path,
                    "test_path": test_path,
                }
            )
    return entries


def _select_benchmark_entries(entries: list[dict], datasets: list[str] | None) -> list[dict]:
    if datasets is None:
        return entries
    requested = set(datasets)
    selected = []
    for entry in entries:
        ds_name = entry["dataset"]
        stem = Path(entry["train_path"]).name[: -len("_TRAIN.ts")]
        ds_dir = Path(entry["train_path"]).parent.name
        if ds_name in requested or stem in requested or ds_dir in requested:
            selected.append(entry)
    return selected



_WOODS_TS_DATASETS = {
    "HHAR": {
        "path": "HHAR/HHAR.h5",
        "envs": ["nexus4", "s3", "s3mini", "lgwatch", "gear"],
    },
    "PCL": {
        "path": "PCL/PCL.h5",
        "envs": ["PhysionetMI", "Cho2017", "Lee2019_MI"],
    },
}


def _woods_dataset_key(root: Path, h5_path: Path) -> str:
    rel_stem = h5_path.relative_to(root).with_suffix("")
    if h5_path.stem == h5_path.parent.name:
        return h5_path.parent.name
    return rel_stem.as_posix()


def _discover_woods_h5_datasets(woods_path: str) -> dict[str, dict]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("WOODS HDF5 evaluation requires h5py in the active Python environment.") from exc

    root = Path(woods_path).expanduser()
    datasets: dict[str, dict] = {}
    if not root.is_dir():
        return datasets

    h5_paths = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".h5"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    for h5_path in h5_paths:
        ds_name = _woods_dataset_key(root, h5_path)
        try:
            with h5py.File(h5_path, "r") as f:
                envs = [
                    str(env)
                    for env in f.keys()
                    if hasattr(f[env], "keys") and "data" in f[env] and "labels" in f[env]
                ]
        except OSError as exc:
            print(f"[WOODS] skip unreadable HDF5 file {h5_path}: {exc}", file=sys.stderr)
            continue
        if len(envs) >= 2:
            datasets[ds_name] = {
                "path": str(h5_path.relative_to(root)),
                "envs": envs,
            }
    return datasets


def _woods_dataset_names(woods_path: str, datasets: list[str] | None) -> list[str]:
    discovered = _discover_woods_h5_datasets(woods_path)
    if not discovered:
        discovered = dict(_WOODS_TS_DATASETS)

    if datasets is None:
        return [
            f"{ds_name}:{env}"
            for ds_name, meta in discovered.items()
            for env in meta["envs"]
        ]

    selected = []
    for requested in datasets:
        if ":" in requested:
            ds_name, env_name = requested.split(":", 1)
            if ds_name not in discovered:
                raise ValueError(f"Unknown WOODS time-series dataset: {ds_name}")
            if env_name not in discovered[ds_name]["envs"]:
                raise ValueError(f"Unknown WOODS env for {ds_name}: {env_name}")
            selected.append(requested)
            continue
        if requested not in discovered:
            raise ValueError(f"Unknown WOODS time-series dataset: {requested}")
        selected.extend(f"{requested}:{env}" for env in discovered[requested]["envs"])
    return selected


def _load_woods_h5_split(
    woods_path: str,
    name: str,
    target_len: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("WOODS HDF5 evaluation requires h5py in the active Python environment.") from exc

    if ":" not in name:
        raise ValueError("WOODS dataset must be '<dataset>:<test_env>', for example 'HHAR:nexus4'.")
    ds_name, test_env = name.split(":", 1)
    discovered = _discover_woods_h5_datasets(woods_path)
    if not discovered:
        discovered = dict(_WOODS_TS_DATASETS)
    if ds_name not in discovered:
        raise ValueError(f"Unknown WOODS time-series dataset: {ds_name}")

    meta = discovered[ds_name]
    envs = list(meta["envs"])
    if test_env not in envs:
        raise ValueError(f"Unknown WOODS env for {ds_name}: {test_env}")

    h5_path = Path(woods_path).expanduser() / str(meta["path"])
    if not h5_path.is_file():
        raise FileNotFoundError(f"WOODS HDF5 file not found: {h5_path}")

    train_xs: list[np.ndarray] = []
    train_ys: list[np.ndarray] = []
    test_x: np.ndarray | None = None
    test_y: np.ndarray | None = None

    with h5py.File(h5_path, "r") as f:
        for env in envs:
            X = np.asarray(f[env]["data"][...], dtype=np.float32)
            y = np.asarray(f[env]["labels"][...]).reshape(-1)
            if X.ndim != 3:
                raise ValueError(f"Expected WOODS data for {ds_name}:{env} to be 3D, got {X.shape}")
            X = np.transpose(X, (0, 2, 1))
            X = set_nan_to_zero(X)
            X = _resize_timeseries(X, target_len)
            if env == test_env:
                test_x = X
                test_y = y
            else:
                train_xs.append(X)
                train_ys.append(y)

    if test_x is None or test_y is None or not train_xs:
        raise ValueError(f"Could not build WOODS split for {name}")

    return np.concatenate(train_xs, axis=0), np.concatenate(train_ys, axis=0), test_x, test_y


def transform_features(
    network,
    x: np.ndarray,
    device: str,
    batch_size: int = 512,
    logger=None,
    dataset_name: str = "",
    split_name: str = "",
) -> np.ndarray:
    """Extract Mantis features, applying the univariate network channel-by-channel."""
    network.eval()
    x_tensor = torch.tensor(x, dtype=torch.float)
    channel_features = []
    n_channels = int(x_tensor.shape[1])

    with torch.no_grad():
        for channel_idx in range(n_channels):
            if logger is not None and (
                channel_idx == 0 or channel_idx == n_channels - 1 or (channel_idx + 1) % 10 == 0
            ):
                _log_progress(
                    logger,
                    f"[{dataset_name}] Extract {split_name}: channel {channel_idx + 1}/{n_channels}",
                )
            ds = TensorDataset(x_tensor[:, [channel_idx], :])
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
            outs = []
            for (xb,) in loader:
                outs.append(network(xb.to(device)).cpu())
            channel_features.append(torch.cat(outs, dim=0))

    return torch.cat(channel_features, dim=1).numpy()


def _mean_range(values):
    if not values:
        return None, None
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.max() - arr.min())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MantisV2 zero-shot features on UEA datasets. "
            "Feature layer and token aggregation are configurable."
        )
    )
    parser.add_argument(
        "--dataPath",
        type=str,
        default="/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UCRdata/",
        help="Path to the UCR root folder required by DataReader initialization.",
    )
    parser.add_argument(
        "--ueaPath",
        type=str,
        default="/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UEAData/",
        help="Optional UEA root path required by DataReader initialization.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=["uea", "mvcore", "woods"],
        default="uea",
        help="Dataset suite: original UEA, MV-core_66 .ts benchmark, or WOODS HDF5 benchmark.",
    )
    parser.add_argument(
        "--mvcorePath",
        type=str,
        default="/data0/fangjuntao2025/benchmarks/MV-core_66/",
        help="Root path for the MV-core_66 benchmark .ts datasets.",
    )
    parser.add_argument(
        "--woodsPath",
        "--woods_path",
        dest="woodsPath",
        type=str,
        default="/data0/fangjuntao2025/benchmarks/woods_data/",
        help="Root path for the WOODS HDF5 benchmark datasets.",
    )
    parser.add_argument(
        "--transform_ts_size",
        type=int,
        default=512,
        help="Time-series length after interpolation. Use <=0 to keep original length.",
    )
    parser.add_argument(
        "--modelPath",
        type=str,
        default="paris-noah/MantisV2",
        help="Local checkpoint path or Hugging Face repo id for MantisV2.",
    )
    parser.add_argument(
        "--outputPath",
        type=str,
        default="results_testMantisV2_UEA_acc.log",
        help="Path to save text logs.",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["logreg", "logreg_scaled", "rf", "svm", "svm2", "knn", "nc", "all"],
        default="logreg",
        help="Downstream classifier to evaluate on frozen MantisV2 features.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Only run these dataset names. mvcore accepts directory names or file stems; woods accepts dataset or dataset:env.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for the default single run. Pass --seeds to run more than once.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run evaluation with these exact seeds.",
    )
    parser.add_argument(
        "--return_transf_layer",
        type=int,
        default=2,
        help="Transformer layer to return, 0-based. Use -1 for the final layer.",
    )
    parser.add_argument(
        "--output_token",
        type=str,
        choices=["cls_token", "mean_token", "combined"],
        default="combined",
        help="Token aggregation for MantisV2 features.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size for MantisV2 feature extraction.",
    )
    parser.add_argument(
        "--rf_n_estimators",
        type=int,
        default=100,
        help="Number of trees for RandomForestClassifier.",
    )
    parser.add_argument(
        "--save_metrics_jsonl",
        type=str,
        default=None,
        help="Optional path to append one JSON record per dataset/classifier/seed.",
    )
    parser.add_argument(
        "--save_metrics_csv",
        type=str,
        default=None,
        help="Optional path to save all metric records as CSV.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, filename=args.outputPath, format="%(message)s")
    logger = logging.getLogger(__name__)

    if args.seeds is not None:
        seeds = list(args.seeds)
    else:
        seeds = [int(args.seed)]
    set_global_seed(seeds[0])

    classifier_keys = (
        ["logreg", "logreg_scaled", "rf", "svm", "svm2", "knn", "nc"]
        if args.classifier == "all"
        else [args.classifier]
    )

    print(f"Logger name: {args.outputPath}")
    print(f"MantisV2 model: {args.modelPath}")
    print(f"Feature setting: return_transf_layer={args.return_transf_layer}, output_token={args.output_token}")
    print(f"Seeds: {seeds}")
    logger.info(f"MantisV2 model: {args.modelPath}")
    logger.info(f"Feature setting: return_transf_layer={args.return_transf_layer}, output_token={args.output_token}")
    logger.info(f"Seeds: {seeds}")

    transform_ts_size = None if int(args.transform_ts_size) <= 0 else int(args.transform_ts_size)
    reader = None
    if args.suite == "uea":
        reader = DataReader(UCR_data_path=args.dataPath, UEA_data_path=args.ueaPath, transform_ts_size=transform_ts_size)
        dataset_entries = [
            {"suite": "uea", "dataset": name, "train_path": None, "test_path": None}
            for name in (args.datasets if args.datasets is not None else reader.dataset_list_uea)
        ]
    elif args.suite == "mvcore":
        dataset_entries = [
            {**entry, "suite": "mvcore"}
            for entry in _select_benchmark_entries(_discover_ts_pairs(args.mvcorePath), args.datasets)
        ]
    elif args.suite == "woods":
        dataset_entries = [
            {"suite": "woods", "dataset": name, "train_path": None, "test_path": None}
            for name in _woods_dataset_names(args.woodsPath, args.datasets)
        ]
    else:
        raise ValueError(f"Unknown suite: {args.suite}")
    print(f"Suite: {args.suite}; datasets: {len(dataset_entries)}")
    logger.info(f"Suite: {args.suite}; datasets: {len(dataset_entries)}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    network = MantisV2(
        return_transf_layer=args.return_transf_layer,
        output_token=args.output_token,
        device=device,
        pre_training=False,
    )
    network = network.from_pretrained(args.modelPath)
    records = []
    results = {classifier_key: [] for classifier_key in classifier_keys}

    for entry in dataset_entries:
        ds_name = entry["dataset"]
        suite_name = entry["suite"]
        try:
            _log_progress(logger, f"[{suite_name}:{ds_name}] Start dataset")

            _log_progress(logger, f"[{suite_name}:{ds_name}] Reading train/test data")
            if suite_name == "uea":
                if reader is None:
                    raise RuntimeError("DataReader is not initialized for UEA evaluation.")
                if ds_name not in reader.dataset_list_uea:
                    raise ValueError(f"Dataset '{ds_name}' not found under UEA")
                X_train, y_train = reader.read_dataset(ds_name, which_set="train")
                X_test, y_test = reader.read_dataset(ds_name, which_set="test")
            elif suite_name == "mvcore":
                X_train, y_train = _read_ts_file(Path(entry["train_path"]), transform_ts_size)
                X_test, y_test = _read_ts_file(Path(entry["test_path"]), transform_ts_size)
            elif suite_name == "woods":
                X_train, y_train, X_test, y_test = _load_woods_h5_split(args.woodsPath, ds_name, transform_ts_size)
            else:
                raise ValueError(f"Unknown suite: {suite_name}")
            y_train, y_test, n_classes = _remap_labels(y_train, y_test)
            n_train = int(len(X_train))
            n_test = int(len(X_test))
            _log_progress(
                logger,
                (
                    f"[{ds_name}] Loaded data: train={n_train}, test={n_test}, "
                    f"classes={n_classes}, shape_train={tuple(X_train.shape)}, shape_test={tuple(X_test.shape)}"
                ),
            )

            _log_progress(logger, f"[{ds_name}] Extract train features")
            enc_train_start_ms = _now_ms(device)
            Z_train = transform_features(
                network,
                X_train,
                device=device,
                batch_size=args.batch_size,
                logger=logger,
                dataset_name=ds_name,
                split_name="train",
            )
            enc_train_ms = _now_ms(device) - enc_train_start_ms
            _log_progress(logger, f"[{ds_name}] Train features done: shape={tuple(Z_train.shape)}, ms={enc_train_ms:.2f}")

            _log_progress(logger, f"[{ds_name}] Extract test features")
            enc_test_start_ms = _now_ms(device)
            Z_test = transform_features(
                network,
                X_test,
                device=device,
                batch_size=args.batch_size,
                logger=logger,
                dataset_name=ds_name,
                split_name="test",
            )
            enc_test_ms = _now_ms(device) - enc_test_start_ms
            feature_dim = int(Z_train.shape[1])
            _log_progress(logger, f"[{ds_name}] Test features done: shape={tuple(Z_test.shape)}, ms={enc_test_ms:.2f}")

            for classifier_key in classifier_keys:
                per_seed_accs = []
                for seed in seeds:
                    set_global_seed(seed)
                    clf = _build_classifier(classifier_key, seed, rf_n_estimators=args.rf_n_estimators)

                    _log_progress(logger, f"[{ds_name}] Fit classifier={classifier_key}, seed={seed}")
                    fit_start_ms = _now_ms("cpu")
                    clf.fit(Z_train, y_train)
                    fit_ms = _now_ms("cpu") - fit_start_ms

                    _log_progress(logger, f"[{ds_name}] Predict classifier={classifier_key}, seed={seed}")
                    pred_start_ms = _now_ms("cpu")
                    y_pred = clf.predict(Z_test)
                    pred_ms = _now_ms("cpu") - pred_start_ms

                    acc = float((y_pred == y_test).mean())
                    per_seed_accs.append(acc)

                    record = {
                        "dataset": ds_name,
                        "suite": suite_name,
                        "classifier": classifier_key,
                        "seed": int(seed),
                        "acc": acc,
                        "n_train": n_train,
                        "n_test": n_test,
                        "n_classes": n_classes,
                        "feature_dim": feature_dim,
                        "encoder_train_ms": float(enc_train_ms),
                        "encoder_test_ms": float(enc_test_ms),
                        "classifier_fit_ms": float(fit_ms),
                        "classifier_predict_ms": float(pred_ms),
                        "end_to_end_ms": float(enc_train_ms + enc_test_ms + fit_ms + pred_ms),
                    }
                    records.append(record)
                    logger.info("[MetricsJSON]" + json.dumps(record, ensure_ascii=False, sort_keys=True))
                    print("[MetricsJSON]" + json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)
                    if args.save_metrics_jsonl is not None:
                        _append_jsonl_record(args.save_metrics_jsonl, record)

                mean_acc, range_acc = _mean_range(per_seed_accs)
                results[classifier_key].append(
                    {
                        "dataset": ds_name,
                        "train_size": n_train,
                        "test_size": n_test,
                        "mean_acc": mean_acc,
                        "range_acc": range_acc,
                        "accs": per_seed_accs,
                    }
                )
                msg = (
                    f"[{ds_name}] {classifier_key} - Test Mean: {mean_acc:.4f}, "
                    f"Range: {range_acc:.4f}, Accs: {per_seed_accs}"
                )
                _log_progress(logger, msg)

        except RuntimeError as e:
            if "out of memory" in str(e).lower() and _is_cuda_device(device):
                torch.cuda.empty_cache()
            msg = f"Failed on {suite_name} dataset {ds_name}: {e}"
            print(msg, flush=True)
            logger.warning(msg)
            continue
        except Exception as e:
            msg = f"Failed on {suite_name} dataset {ds_name}: {e}"
            print(msg, flush=True)
            logger.warning(msg)
            continue

    for classifier_key, classifier_results in results.items():
        if not classifier_results:
            continue
        classifier_results.sort(key=lambda x: x["mean_acc"])
        logger.info(f"\nClassification summary ({classifier_key}) sorted by mean test accuracy, worst first:")
        for idx, entry in enumerate(classifier_results, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, "
                f"Test size: {entry['test_size']}, Test Mean: {entry['mean_acc']:.4f}, "
                f"Test Range: {entry['range_acc']:.4f}, Accs: {entry['accs']}"
            )

        per_seed_dataset_means = []
        for seed_idx, _seed in enumerate(seeds):
            vals = [entry["accs"][seed_idx] for entry in classifier_results if len(entry["accs"]) > seed_idx]
            if vals:
                per_seed_dataset_means.append(float(np.mean(vals)))
        if per_seed_dataset_means:
            overall_mean, overall_range = _mean_range(per_seed_dataset_means)
            summary = (
                f"[Overall] {classifier_key}: per-seed dataset means="
                f"{[round(x, 6) for x in per_seed_dataset_means]}, "
                f"mean={overall_mean:.4f}, range={overall_range:.4f}"
            )
            _log_progress(logger, summary)

    if args.save_metrics_csv is not None:
        _save_records_csv(args.save_metrics_csv, records)
        logger.info(f"Saved metrics CSV to {args.save_metrics_csv}")

    if not records:
        logger.warning("No valid datasets to compute accuracy.")


if __name__ == "__main__":
    main()
