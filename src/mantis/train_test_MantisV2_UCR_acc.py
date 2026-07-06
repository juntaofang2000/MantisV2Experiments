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
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="l2", random_state=seed, max_iter=2000),
        )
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
            "Evaluate MantisV2 zero-shot features on UCR datasets. "
            "Feature layer and token aggregation are configurable."
        )
    )
    parser.add_argument(
        "--dataPath",
        type=str,
        default="/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UCRdata/",
        help="Path to the root folder containing UCRArchive_2018/.",
    )
    parser.add_argument(
        "--ueaPath",
        type=str,
        default="/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UEAData/",
        help="Optional UEA root path required by DataReader initialization.",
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
        default="results_testMantisV2_UCR_acc.log",
        help="Path to save text logs.",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        choices=["logreg", "logreg_scaled", "rf", "logreg_rf", "svm", "svm2", "knn", "nc", "all"],
        default="logreg",
        help="Downstream classifier to evaluate on frozen MantisV2 features.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=None,
        help="Only run these UCR dataset names. Default: run all available UCR datasets.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed. If --seeds is absent, 5 reproducible seeds are generated from this value.",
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
        "--device",
        type=str,
        default=None,
        help="Torch device for feature extraction. Default: cuda:0 if available, else cpu.",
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
        rng = np.random.default_rng(args.seed)
        seeds = rng.integers(low=0, high=1_000_000_000, size=5, dtype=np.int64).tolist()
    set_global_seed(seeds[0])

    if args.classifier == "all":
        classifier_keys = ["logreg", "logreg_scaled", "rf", "svm", "svm2", "knn", "nc"]
    elif args.classifier == "logreg_rf":
        classifier_keys = ["logreg", "rf"]
    else:
        classifier_keys = [args.classifier]

    print(f"Logger name: {args.outputPath}")
    print(f"MantisV2 model: {args.modelPath}")
    print(f"Feature setting: return_transf_layer={args.return_transf_layer}, output_token={args.output_token}")
    print(f"Seeds: {seeds}")
    logger.info(f"MantisV2 model: {args.modelPath}")
    logger.info(f"Feature setting: return_transf_layer={args.return_transf_layer}, output_token={args.output_token}")
    logger.info(f"Seeds: {seeds}")

    reader = DataReader(UCR_data_path=args.dataPath, UEA_data_path=args.ueaPath)
    dataset_list = args.datasets if args.datasets is not None else reader.dataset_list_ucr

    device = args.device if args.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if _is_cuda_device(device):
        torch.cuda.set_device(torch.device(device))

    network = MantisV2(
        return_transf_layer=args.return_transf_layer,
        output_token=args.output_token,
        device=device,
        pre_training=False,
    )
    network = network.from_pretrained(args.modelPath)
    records = []
    results = {classifier_key: [] for classifier_key in classifier_keys}

    for ds_name in dataset_list:
        try:
            _log_progress(logger, f"[{ds_name}] Start dataset")
            if ds_name not in reader.dataset_list_ucr:
                raise ValueError(f"Dataset '{ds_name}' not found under UCRArchive_2018")

            _log_progress(logger, f"[{ds_name}] Reading train/test data")
            X_train, y_train = reader.read_dataset(ds_name, which_set="train")
            X_test, y_test = reader.read_dataset(ds_name, which_set="test")
            n_train = int(len(X_train))
            n_test = int(len(X_test))
            n_classes = int(len(np.unique(y_train)))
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
                    print("[MetricsJSON]" + json.dumps(record, ensure_ascii=False, sort_keys=True))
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
                print(msg)
                logger.info(msg)

        except RuntimeError as e:
            if "out of memory" in str(e).lower() and _is_cuda_device(device):
                torch.cuda.empty_cache()
            msg = f"Failed on UCR dataset {ds_name}: {e}"
            print(msg)
            logger.warning(msg)
            continue
        except Exception as e:
            msg = f"Failed on UCR dataset {ds_name}: {e}"
            print(msg)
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
            print(summary)
            logger.info(summary)

    if args.save_metrics_csv is not None:
        _save_records_csv(args.save_metrics_csv, records)
        logger.info(f"Saved metrics CSV to {args.save_metrics_csv}")

    if not records:
        logger.warning("No valid UCR datasets to compute accuracy.")


if __name__ == "__main__":
    main()
