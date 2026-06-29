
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
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import NearestCentroid
from sklearn.svm import LinearSVC, SVC
from torch.utils.data import DataLoader, TensorDataset
# 1. Import from custom modules
from data_reader import DataReader                 # Your DataReader
from mantis.architecture import Mantis8M       # NOTE: overridden below to mantis_dev version
from mantis.trainer import MantisTrainer       # NOTE: overridden below to mantis_dev version
from mantis_dev.architecture import Mantis8MRelu

from sklearn.metrics.pairwise import cosine_similarity

# --- local mantis_dev path setup ---
CURRENT_DIR = Path(__file__).resolve().parent
MANTIS_DEV_DIR = CURRENT_DIR / "mantis_dev"
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if MANTIS_DEV_DIR.exists() and str(MANTIS_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(MANTIS_DEV_DIR))

# from mantis_dev.architecture import Mantis8MWithFDDM
# from mantis_dev.architecture import Mantis8M as DevMantis8M
# from mantis_dev.trainer.trainer import Mantis8MWithFDDMTrainer, MantisTrainer as DevMantisTrainer

# Use mantis_dev implementations to match checkpoint format (net_param/other_param)
# Mantis8M = DevMantis8M  gateAttention
# MantisTrainer = DevMantisTrainer



def per_class_centroid_cosines(Ztr, ytr, Zte, yte):
    """Calculate per-class centroid cosine similarity"""
    classes = np.unique(ytr)
    out = {}
    for c in classes:
        ztrc = Ztr[ytr == c]
        ztec = Zte[yte == c]
        if len(ztrc) == 0 or len(ztec) == 0:
            out[c] = np.nan
            continue
        cent = ztrc.mean(0, keepdims=True)
        out[c] = cosine_similarity(ztec, cent).mean()
    return out

def class_margin_ratio(Ztr, ytr, metric='euclidean'):
    """Calculate class margin ratio (min inter-centroid dist / mean within-class scatter)"""
    classes = np.unique(ytr)
    cents = []
    within = []
    for c in classes:
        z = Ztr[ytr == c]
        if len(z) <= 1:
            continue
        cents.append(z.mean(0))
        within.append(pairwise_distances(z, z.mean(0, keepdims=True), metric=metric).mean())
    
    if len(cents) < 2:  # Need at least 2 classes to calculate inter-class distance
        return np.nan
    
    cents = np.vstack(cents)
    min_inter = pairwise_distances(cents).astype(float)
    np.fill_diagonal(min_inter, np.inf)
    min_inter = min_inter.min()
    return min_inter / (np.mean(within) + 1e-9)

def train_test_discriminator(Ztr, Zte, seed=42):
    """Train a discriminator to distinguish between train and test samples"""
    X = np.vstack([Ztr, Zte])
    y = np.hstack([np.zeros(len(Ztr)), np.ones(len(Zte))])
    clf = LogisticRegression(max_iter=1000, solver='saga', random_state=seed)
    return cross_val_score(clf, X, y, cv=5, scoring='accuracy').mean()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _encode_labels(y_train: np.ndarray, y_test: np.ndarray):
    classes = np.unique(y_train)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    ytr = np.asarray([class_to_idx[c] for c in y_train], dtype=np.int64)
    yte = np.asarray([class_to_idx.get(c, -1) for c in y_test], dtype=np.int64)
    if (yte < 0).any():
        raise ValueError("Test labels contain unseen class not present in train set")
    return ytr, yte, len(classes)


def _is_cuda_device(device) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.device(device).type == "cuda"
    except (TypeError, RuntimeError, ValueError):
        return False


def _cuda_sync_if_needed(device) -> None:
    if _is_cuda_device(device):
        torch.cuda.synchronize(device)


def _now_ms(device) -> float:
    _cuda_sync_if_needed(device)
    return time.perf_counter() * 1000.0


def _reset_peak_mem(device) -> None:
    if _is_cuda_device(device):
        torch.cuda.reset_peak_memory_stats(device)


def _get_peak_mem_mb(device):
    if not _is_cuda_device(device):
        return 0.0, 0.0
    allocated_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 2)
    return float(allocated_mb), float(reserved_mb)


def _get_benchmark_count(n_test: int, benchmark_runtime: bool, benchmark_only_first_n_test: int) -> int:
    if n_test <= 0:
        return 0
    if benchmark_runtime and benchmark_only_first_n_test > 0:
        return int(min(n_test, benchmark_only_first_n_test))
    return int(n_test)


def _warmup_predict(clf, Z_test_bench: np.ndarray, benchmark_warmup: int) -> None:
    if benchmark_warmup <= 0 or len(Z_test_bench) == 0:
        return
    warmup_slice = Z_test_bench[: min(len(Z_test_bench), 8)]
    for _ in range(int(benchmark_warmup)):
        clf.predict(warmup_slice)


def fit_and_predict_with_timing(
    clf,
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    benchmark_runtime: bool = False,
    single_query_trials: int = 32,
    benchmark_warmup: int = 1,
    benchmark_only_first_n_test: int = 0,
):
    fit_start_ms = _now_ms("cpu")
    clf.fit(Z_train, y_train)
    fit_end_ms = _now_ms("cpu")
    classifier_fitting_time_ms = fit_end_ms - fit_start_ms

    n_test_bench = _get_benchmark_count(len(Z_test), benchmark_runtime, benchmark_only_first_n_test)
    Z_test_bench = Z_test[:n_test_bench]

    if benchmark_runtime:
        _warmup_predict(clf, Z_test_bench, benchmark_warmup)

    if n_test_bench > 0:
        pred_start_ms = _now_ms("cpu")
        y_pred_bench = clf.predict(Z_test_bench)
        pred_end_ms = _now_ms("cpu")
        prediction_only_total_ms = pred_end_ms - pred_start_ms
    else:
        y_pred_bench = np.asarray([], dtype=y_train.dtype if len(y_train) > 0 else np.int64)
        prediction_only_total_ms = 0.0

    if n_test_bench == len(Z_test):
        y_pred = y_pred_bench
    else:
        y_pred = clf.predict(Z_test)

    single_query_latency_ms = 0.0
    if benchmark_runtime and n_test_bench > 0:
        trial_count = min(int(single_query_trials), n_test_bench)
        single_query_latencies = []
        for idx in range(trial_count):
            start_ms = _now_ms("cpu")
            clf.predict(Z_test_bench[idx:idx + 1])
            end_ms = _now_ms("cpu")
            single_query_latencies.append(end_ms - start_ms)
        if single_query_latencies:
            single_query_latency_ms = float(np.mean(single_query_latencies))

    amortized_latency_ms_per_query = (
        float(prediction_only_total_ms) / float(n_test_bench) if n_test_bench > 0 else 0.0
    )
    throughput_qps = (
        float(n_test_bench) / (float(prediction_only_total_ms) / 1000.0)
        if prediction_only_total_ms > 0.0
        else 0.0
    )

    return {
        "y_pred": y_pred,
        "query_count_benchmarked": int(n_test_bench),
        "classifier_fitting_time_ms": float(classifier_fitting_time_ms),
        "prediction_only_total_ms": float(prediction_only_total_ms),
        "single_query_latency_ms": float(single_query_latency_ms),
        "amortized_latency_ms_per_query": float(amortized_latency_ms_per_query),
        "throughput_qps": float(throughput_qps),
    }


def _ensure_parent_dir(path_str: str) -> None:
    path = Path(path_str)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def _append_jsonl_record(path_str: str, record: dict) -> None:
    _ensure_parent_dir(path_str)
    with open(path_str, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _save_records_csv(path_str: str, records: list, fieldnames: list) -> None:
    _ensure_parent_dir(path_str)
    with open(path_str, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def _safe_float_mean(values):
    clean_values = []
    for value in values:
        if value is None:
            continue
        try:
            if np.isnan(value):
                continue
        except TypeError:
            pass
        clean_values.append(float(value))
    if not clean_values:
        return None
    return float(np.mean(clean_values))


METRIC_FIELD_ORDER = [
    "dataset",
    "classifier",
    "seed",
    "acc",
    "n_train",
    "n_test",
    "n_classes",
    "support_size_used",
    "context_size_used",
    "query_count",
    "query_count_benchmarked",
    "query_batch_size",
    "encoder_train_ms",
    "encoder_test_ms",
    "encoder_total_ms",
    "classifier_fitting_time_ms",
    "prediction_only_total_ms",
    "single_query_latency_ms",
    "amortized_latency_ms_per_query",
    "end_to_end_total_ms",
    "throughput_qps",
    "peak_gpu_mem_mb",
    "peak_gpu_mem_reserved_mb",
    "adapter_ms_total",
    "icl_head_ms_total",
    "ensemble_ms_total",
    "hierarchy_ms_total",
    "support_setup_ms",
    "max_feasible_context_before_oom",
    "oom_happened",
    "mode",
    "suite",
]


def train_eval_mlp_with_timing(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    device: str,
    hidden_dim: int = 256,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    benchmark_runtime: bool = False,
    benchmark_warmup: int = 1,
    single_query_trials: int = 32,
    benchmark_only_first_n_test: int = 0,
):
    """Single-layer linear head (1-layer MLP): Linear, trained with CE on frozen features."""
    set_global_seed(seed)

    ytr, yte, num_classes = _encode_labels(y_train, y_test)

    Xtr = torch.from_numpy(np.asarray(Z_train, dtype=np.float32))
    Xte = torch.from_numpy(np.asarray(Z_test, dtype=np.float32))
    ytr_t = torch.from_numpy(ytr)
    yte_t = torch.from_numpy(yte)

    in_dim = int(Xtr.shape[1])
    # 1-layer MLP == linear classifier head
    model = nn.Linear(in_dim, num_classes).to(device)

    ds = TensorDataset(Xtr, ytr_t)
    # Use a seeded generator for deterministic shuffling
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    fit_start_ms = _now_ms(device)
    model.train()
    for _ in range(int(epochs)):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    fit_end_ms = _now_ms(device)
    classifier_fitting_time_ms = fit_end_ms - fit_start_ms

    n_test_bench = _get_benchmark_count(len(Xte), benchmark_runtime, benchmark_only_first_n_test)
    Xte_bench = Xte[:n_test_bench]

    model.eval()
    with torch.no_grad():
        if benchmark_runtime and n_test_bench > 0 and benchmark_warmup > 0:
            warmup_slice = Xte_bench[: min(n_test_bench, 8)].to(device)
            for _ in range(int(benchmark_warmup)):
                model(warmup_slice)

        if n_test_bench > 0:
            pred_start_ms = _now_ms(device)
            logits_bench = model(Xte_bench.to(device))
            pred_end_ms = _now_ms(device)
            prediction_only_total_ms = pred_end_ms - pred_start_ms
        else:
            logits_bench = torch.empty((0, num_classes), device=device)
            prediction_only_total_ms = 0.0

        if n_test_bench == len(Xte):
            preds = torch.argmax(logits_bench, dim=1).cpu().numpy()
        else:
            logits = model(Xte.to(device))
            preds = torch.argmax(logits, dim=1).cpu().numpy()

        single_query_latency_ms = 0.0
        if benchmark_runtime and n_test_bench > 0:
            trial_count = min(int(single_query_trials), n_test_bench)
            single_query_latencies = []
            for idx in range(trial_count):
                start_ms = _now_ms(device)
                model(Xte_bench[idx:idx + 1].to(device))
                end_ms = _now_ms(device)
                single_query_latencies.append(end_ms - start_ms)
            if single_query_latencies:
                single_query_latency_ms = float(np.mean(single_query_latencies))

    acc = float((preds == yte).mean())
    amortized_latency_ms_per_query = (
        float(prediction_only_total_ms) / float(n_test_bench) if n_test_bench > 0 else 0.0
    )
    throughput_qps = (
        float(n_test_bench) / (float(prediction_only_total_ms) / 1000.0)
        if prediction_only_total_ms > 0.0
        else 0.0
    )

    return {
        "acc": float(acc),
        "query_count_benchmarked": int(n_test_bench),
        "classifier_fitting_time_ms": float(classifier_fitting_time_ms),
        "prediction_only_total_ms": float(prediction_only_total_ms),
        "single_query_latency_ms": float(single_query_latency_ms),
        "amortized_latency_ms_per_query": float(amortized_latency_ms_per_query),
        "throughput_qps": float(throughput_qps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test pretrained Mantis8MWithFDDM on UCR datasets")
    parser.add_argument("--dataPath", type=str,
                        default='/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UCRdata/',
                        help="Path to the root folder containing UCR datasets")
    parser.add_argument("--ueaPath", type=str,
                        default='/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/UEAData/',
                        help="Optional path to UEA datasets (required by DataReader interface)")
    parser.add_argument("--modelPath", type=str, default="/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/Models/Mantis/Mantis_cheickpoint",
                        help="Path to the pretrained checkpoint")
    parser.add_argument("--outputPath", type=str, default='results_testMantisHugganFace_20260119.log',
                        help="Path to save the log results")
    parser.add_argument("--classifier", type=str, choices=["logreg", "rf", "svm", "svm2", "mlp", "knn", "nc", "both", "all"], default="all",
                        help="Choose which downstream classifier(s) to evaluate")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed. If --seeds is not provided, 5 reproducible random seeds will be generated from this base seed.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Run evaluation multiple times with these seeds (e.g. --seeds 42 43 44).")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Only run these dataset names (e.g. --datasets ECG200). Default: run all available UCR datasets.")
    parser.add_argument("--benchmark_runtime", action="store_true",
                        help="Enable extra runtime benchmarking passes such as warmup and single-query latency.")
    parser.add_argument("--benchmark_warmup", type=int, default=1,
                        help="Number of warmup predict/forward calls before runtime measurement.")
    parser.add_argument("--single_query_trials", type=int, default=32,
                        help="Maximum number of single-query latency trials per run.")
    parser.add_argument("--save_metrics_jsonl", type=str, default=None,
                        help="Optional path to append one JSON metrics record per dataset/classifier/seed.")
    parser.add_argument("--save_metrics_csv", type=str, default=None,
                        help="Optional path to save all metrics records as CSV at the end.")
    parser.add_argument("--print_metrics_json", action="store_true",
                        help="Also print each metrics record as plain JSON, in addition to the prefixed line.")
    parser.add_argument("--benchmark_only_first_n_test", type=int, default=0,
                        help="If > 0, benchmark downstream prediction on only the first N test samples while keeping accuracy on the full test set.")

    args = parser.parse_args()

    DATA_PATH = args.dataPath
    UEA_PATH = args.ueaPath
    MODEL_PATH = args.modelPath
    classifier = args.classifier
    benchmark_runtime = bool(args.benchmark_runtime)
    if args.seeds is not None:
        seeds = list(args.seeds)
    else:
        # Default behavior: run 5 "random" seeds, but keep them reproducible via --seed.
        rng = np.random.default_rng(args.seed)
        seeds = rng.integers(low=0, high=1_000_000_000, size=5, dtype=np.int64).tolist()

    logerName = args.outputPath 
    print(f"Logger name: {logerName}")

    #############################
    # Logging Configuration
    #############################
    logging.basicConfig(level=logging.INFO,filename=logerName, format='%(message)s')
    logger = logging.getLogger(__name__)

    logger.info(f"Seeds: {seeds}")

    runtime_records = []
    classifier_display_names = {
        "logreg": "LogisticRegression",
        "rf": "RandomForest",
        "svm": "LinearSVC",
        "svm2": "SVC",
        "mlp": "MLP1Layer",
        "knn": "KNN",
        "nc": "NearestCentroid",
    }

    if args.save_metrics_jsonl is not None:
        _ensure_parent_dir(args.save_metrics_jsonl)
    if args.save_metrics_csv is not None:
        _ensure_parent_dir(args.save_metrics_csv)

    # ---------------------------
    # 2. Fix random seed for reproducibility
    # ---------------------------
    # Note: seeds are re-set per run (per classifier fit) below.
    set_global_seed(seeds[0])

    # ---------------------------
    # 3. Read UCR data
    # ---------------------------
    reader = DataReader(UCR_data_path=DATA_PATH, UEA_data_path=UEA_PATH)

    # Store train/test data in a dict
    all_data = {}

    dataset_list = args.datasets if args.datasets is not None else reader.dataset_list_ucr

    for ds_name in dataset_list:
        try:
            if ds_name not in reader.dataset_list_ucr:
                raise ValueError(f"Dataset '{ds_name}' not found under UCRArchive_2018")
            X_train, y_train = reader.read_dataset(ds_name, which_set='train')
            X_test,  y_test  = reader.read_dataset(ds_name, which_set='test')

            logger.info(f"Successfully read dataset: {ds_name}")
            logger.info(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

            # Save to dict
            all_data[ds_name] = {
                "X_train": X_train,
                "y_train": y_train,
                "X_test":  X_test,
                "y_test":  y_test
            }

        except Exception as e:
            logger.warning(f"Failed to read dataset {ds_name}: {e}")
            continue

    if len(all_data) == 0:
        raise RuntimeError("No dataset was loaded from UCRArchive_2018. Please check your path or data format.")

    # ---------------------------
    # 4. Load pretrained Mantis model
    # ---------------------------
    # 修改设备设置，确保使用第一张显卡
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(0)  # 显式设置使用第一张显卡

    # mantis_model = Mantis8M(
    #     seq_len=512,       # Must match pretraining
    #     hidden_dim=512,# 256 -> 512
    #     num_patches=32,
    #     scalar_scales=None,
    #     hidden_dim_scalar_enc=32,
    #     epsilon_scalar_enc=1.1,
    #     transf_depth=6,
    #     transf_num_heads=8,
    #     transf_mlp_dim=512,
    #     transf_dim_head=128,
    #     transf_dropout=0.1,
    #     device=device,
    #     pre_training=False
    # )
    #mantis_model = mantis_model.from_pretrained("/data0/fangjuntao2025/CauKer/CauKerOrign/CauKer-main/Models/Mantis/Mantis_cheickpoint")  # Hugging face 上面的Mantis权重
    #trainer = MantisTrainer(device=device, network=mantis_model)
    # mantis_model = Mantis8MWithFDDM(
    #     seq_len=512,
    #     hidden_dim=256,
    #     num_patches=32,
    #     num_channels=1,
    #     scalar_scales=None,
    #     hidden_dim_scalar_enc=32,
    #     epsilon_scalar_enc=1.1,
    #     transf_depth=6,
    #     transf_num_heads=8,
    #     transf_mlp_dim=512,
    #     transf_dim_head=128,
    #     transf_dropout=0.1,
    #     fddm_output_dim=256,
    #     device=device,
    #     pre_training=False,
    # )
    mantis_model = Mantis8M(
        seq_len=512,
        hidden_dim=256,
        num_patches=32,
        scalar_scales=None,
        hidden_dim_scalar_enc=32,
        epsilon_scalar_enc=1.1,
        transf_depth=6,
        transf_num_heads=8,
        transf_mlp_dim=512,
        transf_dim_head=128,
        transf_dropout=0.1,  # 0.1 Mantis   Mantis gate  0.05
        device=device,
        pre_training=False,        
    )
    # trainer = MantisTrainer(device=device, network=mantis_model)
    # trainer.load(MODEL_PATH)
    mantis_model = mantis_model.from_pretrained(MODEL_PATH)
    trainer = MantisTrainer(device=device, network=mantis_model)
    logger.info(f"Pretrained model loaded successfully from {MODEL_PATH}.")

    # ---------------------------
    # 5. Per-dataset feature extraction and classification
    # ---------------------------
    logger.info("Start feature extraction and classification for each UCR dataset...")

    run_logreg = classifier in ("logreg", "both", "all")
    run_rf = classifier in ("rf", "both", "all")
    run_svm = classifier in ("svm", "all")
    run_svm2 = classifier in ("svm2", "all")
    run_mlp = classifier in ("mlp", "all")
    run_knn = classifier in ("knn", "all")
    run_nc = classifier in ("nc", "all")
    active_classifier_keys = [
        key for key, enabled in (
            ("logreg", run_logreg),
            ("rf", run_rf),
            ("svm", run_svm),
            ("svm2", run_svm2),
            ("mlp", run_mlp),
            ("knn", run_knn),
            ("nc", run_nc),
        ) if enabled
    ]

    if not (run_logreg or run_rf or run_svm or run_svm2 or run_mlp or run_knn or run_nc):
        raise ValueError("At least one classifier (logreg, rf, svm, svm2, mlp, knn, nc) must be selected")

    def _build_runtime_record(
        ds_name: str,
        classifier_key: str,
        seed: int,
        acc,
        n_train: int,
        n_test: int,
        n_classes: int,
        encoder_train_ms: float,
        encoder_test_ms: float,
        encoder_total_ms: float,
        query_count_benchmarked: int,
        classifier_fitting_time_ms: float,
        prediction_only_total_ms: float,
        single_query_latency_ms: float,
        amortized_latency_ms_per_query: float,
        throughput_qps: float,
        peak_gpu_mem_mb: float,
        peak_gpu_mem_reserved_mb: float,
        oom_happened: bool,
    ):
        end_to_end_total_ms = float(
            encoder_total_ms + classifier_fitting_time_ms + prediction_only_total_ms
        )
        return {
            "dataset": ds_name,
            "classifier": classifier_display_names[classifier_key],
            "seed": int(seed),
            "acc": None if acc is None else float(acc),
            "n_train": int(n_train),
            "n_test": int(n_test),
            "n_classes": int(n_classes),
            "support_size_used": int(n_train),
            "context_size_used": int(n_train),
            "query_count": int(n_test),
            "query_count_benchmarked": int(query_count_benchmarked),
            "query_batch_size": int(query_count_benchmarked),
            "encoder_train_ms": float(encoder_train_ms),
            "encoder_test_ms": float(encoder_test_ms),
            "encoder_total_ms": float(encoder_total_ms),
            "classifier_fitting_time_ms": float(classifier_fitting_time_ms),
            "prediction_only_total_ms": float(prediction_only_total_ms),
            "single_query_latency_ms": float(single_query_latency_ms),
            "amortized_latency_ms_per_query": float(amortized_latency_ms_per_query),
            "end_to_end_total_ms": float(end_to_end_total_ms),
            "throughput_qps": float(throughput_qps),
            "peak_gpu_mem_mb": float(peak_gpu_mem_mb),
            "peak_gpu_mem_reserved_mb": float(peak_gpu_mem_reserved_mb),
            "adapter_ms_total": 0.0,
            "icl_head_ms_total": 0.0,
            "ensemble_ms_total": 0.0,
            "hierarchy_ms_total": 0.0,
            "support_setup_ms": float(classifier_fitting_time_ms),
            "max_feasible_context_before_oom": None,
            "oom_happened": bool(oom_happened),
            "mode": "baseline",
            "suite": "UCR",
        }

    def _emit_runtime_record(record: dict) -> None:
        runtime_records.append(record)
        prefixed_json = json.dumps(record, ensure_ascii=False, sort_keys=True)
        print("[MetricsJSON]" + prefixed_json)
        logger.info("[MetricsJSON]" + prefixed_json)
        if args.print_metrics_json:
            print(prefixed_json)
        if args.save_metrics_jsonl is not None:
            _append_jsonl_record(args.save_metrics_jsonl, record)

    results = []

    for ds_name, data_dict in all_data.items():
        X_train = data_dict["X_train"]
        y_train = data_dict["y_train"]
        X_test  = data_dict["X_test"]
        y_test  = data_dict["y_test"]
        n_train = int(len(X_train))
        n_test = int(len(X_test))
        n_classes = int(len(np.unique(y_train)))
        oom_happened = False
        encoder_train_ms = 0.0
        encoder_test_ms = 0.0
        encoder_total_ms = 0.0
        encoder_peak_gpu_mem_mb = 0.0
        encoder_peak_gpu_mem_reserved_mb = 0.0

        try:
            _reset_peak_mem(device)
            encoder_train_start_ms = _now_ms(device)
            Z_train = trainer.transform(X_train, batch_size=512, to_numpy=True)
            encoder_train_end_ms = _now_ms(device)
            encoder_train_ms = encoder_train_end_ms - encoder_train_start_ms

            encoder_test_start_ms = _now_ms(device)
            Z_test = trainer.transform(X_test, batch_size=512, to_numpy=True)
            encoder_test_end_ms = _now_ms(device)
            encoder_test_ms = encoder_test_end_ms - encoder_test_start_ms

            encoder_total_ms = float(encoder_train_ms + encoder_test_ms)
            encoder_peak_gpu_mem_mb, encoder_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            oom_happened = True
            encoder_total_ms = float(encoder_train_ms + encoder_test_ms)
            encoder_peak_gpu_mem_mb, encoder_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
            if _is_cuda_device(device):
                torch.cuda.empty_cache()
            logger.warning(f"[{ds_name}] CUDA OOM during feature extraction: {e}")
            print(f"[{ds_name}] CUDA OOM during feature extraction. Skipping classifiers for this dataset.")

            n_test_bench = _get_benchmark_count(
                n_test,
                benchmark_runtime=benchmark_runtime,
                benchmark_only_first_n_test=args.benchmark_only_first_n_test,
            )
            for seed in seeds:
                for classifier_key in active_classifier_keys:
                    record = _build_runtime_record(
                        ds_name=ds_name,
                        classifier_key=classifier_key,
                        seed=seed,
                        acc=None,
                        n_train=n_train,
                        n_test=n_test,
                        n_classes=n_classes,
                        encoder_train_ms=encoder_train_ms,
                        encoder_test_ms=encoder_test_ms,
                        encoder_total_ms=encoder_total_ms,
                        query_count_benchmarked=n_test_bench,
                        classifier_fitting_time_ms=0.0,
                        prediction_only_total_ms=0.0,
                        single_query_latency_ms=0.0,
                        amortized_latency_ms_per_query=0.0,
                        throughput_qps=0.0,
                        peak_gpu_mem_mb=encoder_peak_gpu_mem_mb,
                        peak_gpu_mem_reserved_mb=encoder_peak_gpu_mem_reserved_mb,
                        oom_happened=oom_happened,
                    )
                    _emit_runtime_record(record)
            continue

        entry = {
            "dataset": ds_name,
            "train_size": n_train,
            "test_size": n_test,
            "lr_test_accs": [],
            "rf_test_accs": [],
            "svm_test_accs": [],
            "svm2_test_accs": [],
            "mlp_test_accs": [],
            "knn_test_accs": [],
            "nc_test_accs": [],
            "lr_test_mean": None,
            "lr_test_range": None,
            "rf_test_mean": None,
            "rf_test_range": None,
            "svm_test_mean": None,
            "svm_test_range": None,
            "svm2_test_mean": None,
            "svm2_test_range": None,
            "mlp_test_mean": None,
            "mlp_test_range": None,
            "knn_test_mean": None,
            "knn_test_range": None,
            "nc_test_mean": None,
            "nc_test_range": None,
        }

        # Run multiple seeds for downstream heads, on the same extracted features.
        for seed in seeds:
            set_global_seed(seed)

            if run_logreg:
                lr = LogisticRegression(penalty='l2', random_state=seed, max_iter=100)
                _reset_peak_mem(device)
                lr_metrics = fit_and_predict_with_timing(
                    clf=lr,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test = lr_metrics["y_pred"]
                test_acc = float((y_pred_test == y_test).mean())
                entry["lr_test_accs"].append(test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="logreg",
                    seed=seed,
                    acc=test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=lr_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=lr_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=lr_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=lr_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=lr_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=lr_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_rf:
                rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
                _reset_peak_mem(device)
                rf_metrics = fit_and_predict_with_timing(
                    clf=rf,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test_rf = rf_metrics["y_pred"]
                rf_test_acc = float((y_pred_test_rf == y_test).mean())
                entry["rf_test_accs"].append(rf_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="rf",
                    seed=seed,
                    acc=rf_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=rf_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=rf_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=rf_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=rf_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=rf_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=rf_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_svm:
                # As requested: do NOT standardize features before feeding the classifier.
                svm = LinearSVC(random_state=seed, max_iter=100)
                _reset_peak_mem(device)
                svm_metrics = fit_and_predict_with_timing(
                    clf=svm,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test_svm = svm_metrics["y_pred"]
                svm_test_acc = float((y_pred_test_svm == y_test).mean())
                entry["svm_test_accs"].append(svm_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="svm",
                    seed=seed,
                    acc=svm_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=svm_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=svm_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=svm_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=svm_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=svm_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=svm_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_svm2:
                # SVM v2: kernel SVC (RBF by default), no feature standardization.
                svm2 = SVC(C=1000, gamma="scale")
                _reset_peak_mem(device)
                svm2_metrics = fit_and_predict_with_timing(
                    clf=svm2,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test_svm2 = svm2_metrics["y_pred"]
                svm2_test_acc = float((y_pred_test_svm2 == y_test).mean())
                entry["svm2_test_accs"].append(svm2_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="svm2",
                    seed=seed,
                    acc=svm2_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=svm2_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=svm2_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=svm2_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=svm2_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=svm2_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=svm2_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_mlp:
                _reset_peak_mem(device)
                mlp_metrics = train_eval_mlp_with_timing(
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    y_test=y_test,
                    seed=seed,
                    device=device,
                    benchmark_runtime=benchmark_runtime,
                    benchmark_warmup=args.benchmark_warmup,
                    single_query_trials=args.single_query_trials,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                mlp_test_acc = mlp_metrics["acc"]
                entry["mlp_test_accs"].append(mlp_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="mlp",
                    seed=seed,
                    acc=mlp_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=mlp_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=mlp_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=mlp_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=mlp_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=mlp_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=mlp_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_knn:
                # KNN on frozen features (no standardization, consistent with other heads)
                knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
                _reset_peak_mem(device)
                knn_metrics = fit_and_predict_with_timing(
                    clf=knn,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test_knn = knn_metrics["y_pred"]
                knn_test_acc = float((y_pred_test_knn == y_test).mean())
                entry["knn_test_accs"].append(knn_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="knn",
                    seed=seed,
                    acc=knn_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=knn_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=knn_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=knn_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=knn_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=knn_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=knn_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

            if run_nc:
                # Nearest Centroid classifier: deterministic given fixed train/test.
                # Seed is kept for uniform logging with other heads.
                nc = NearestCentroid()
                _reset_peak_mem(device)
                nc_metrics = fit_and_predict_with_timing(
                    clf=nc,
                    Z_train=Z_train,
                    y_train=y_train,
                    Z_test=Z_test,
                    benchmark_runtime=benchmark_runtime,
                    single_query_trials=args.single_query_trials,
                    benchmark_warmup=args.benchmark_warmup,
                    benchmark_only_first_n_test=args.benchmark_only_first_n_test,
                )
                y_pred_test_nc = nc_metrics["y_pred"]
                nc_test_acc = float((y_pred_test_nc == y_test).mean())
                entry["nc_test_accs"].append(nc_test_acc)
                classifier_peak_gpu_mem_mb, classifier_peak_gpu_mem_reserved_mb = _get_peak_mem_mb(device)
                record = _build_runtime_record(
                    ds_name=ds_name,
                    classifier_key="nc",
                    seed=seed,
                    acc=nc_test_acc,
                    n_train=n_train,
                    n_test=n_test,
                    n_classes=n_classes,
                    encoder_train_ms=encoder_train_ms,
                    encoder_test_ms=encoder_test_ms,
                    encoder_total_ms=encoder_total_ms,
                    query_count_benchmarked=nc_metrics["query_count_benchmarked"],
                    classifier_fitting_time_ms=nc_metrics["classifier_fitting_time_ms"],
                    prediction_only_total_ms=nc_metrics["prediction_only_total_ms"],
                    single_query_latency_ms=nc_metrics["single_query_latency_ms"],
                    amortized_latency_ms_per_query=nc_metrics["amortized_latency_ms_per_query"],
                    throughput_qps=nc_metrics["throughput_qps"],
                    peak_gpu_mem_mb=max(encoder_peak_gpu_mem_mb, classifier_peak_gpu_mem_mb),
                    peak_gpu_mem_reserved_mb=max(
                        encoder_peak_gpu_mem_reserved_mb,
                        classifier_peak_gpu_mem_reserved_mb,
                    ),
                    oom_happened=oom_happened,
                )
                _emit_runtime_record(record)

        # Aggregate per-dataset metrics (mean + range across seeds)
        if run_logreg and entry["lr_test_accs"]:
            arr = np.asarray(entry["lr_test_accs"], dtype=float)
            entry["lr_test_mean"] = float(arr.mean())
            entry["lr_test_range"] = float(arr.max() - arr.min())

        if run_rf and entry["rf_test_accs"]:
            arr = np.asarray(entry["rf_test_accs"], dtype=float)
            entry["rf_test_mean"] = float(arr.mean())
            entry["rf_test_range"] = float(arr.max() - arr.min())

        if run_svm and entry["svm_test_accs"]:
            arr = np.asarray(entry["svm_test_accs"], dtype=float)
            entry["svm_test_mean"] = float(arr.mean())
            entry["svm_test_range"] = float(arr.max() - arr.min())

        if run_svm2 and entry["svm2_test_accs"]:
            arr = np.asarray(entry["svm2_test_accs"], dtype=float)
            entry["svm2_test_mean"] = float(arr.mean())
            entry["svm2_test_range"] = float(arr.max() - arr.min())

        if run_mlp and entry["mlp_test_accs"]:
            arr = np.asarray(entry["mlp_test_accs"], dtype=float)
            entry["mlp_test_mean"] = float(arr.mean())
            entry["mlp_test_range"] = float(arr.max() - arr.min())

        if run_knn and entry["knn_test_accs"]:
            arr = np.asarray(entry["knn_test_accs"], dtype=float)
            entry["knn_test_mean"] = float(arr.mean())
            entry["knn_test_range"] = float(arr.max() - arr.min())

        if run_nc and entry["nc_test_accs"]:
            arr = np.asarray(entry["nc_test_accs"], dtype=float)
            entry["nc_test_mean"] = float(arr.mean())
            entry["nc_test_range"] = float(arr.max() - arr.min())

        # Console preview (mean/range)
        if run_logreg and entry["lr_test_mean"] is not None:
            print(f"[{ds_name}] Logistic Regression - Test Mean: {entry['lr_test_mean']:.4f}, Range: {entry['lr_test_range']:.4f}, Accs: {entry['lr_test_accs']}")
        if run_rf and entry["rf_test_mean"] is not None:
            print(f"[{ds_name}] Random Forest - Test Mean: {entry['rf_test_mean']:.4f}, Range: {entry['rf_test_range']:.4f}, Accs: {entry['rf_test_accs']}")
        if run_svm and entry["svm_test_mean"] is not None:
            print(f"[{ds_name}] SVM (Linear) - Test Mean: {entry['svm_test_mean']:.4f}, Range: {entry['svm_test_range']:.4f}, Accs: {entry['svm_test_accs']}")
        if run_svm2 and entry["svm2_test_mean"] is not None:
            print(f"[{ds_name}] SVM v2 (SVC) - Test Mean: {entry['svm2_test_mean']:.4f}, Range: {entry['svm2_test_range']:.4f}, Accs: {entry['svm2_test_accs']}")
        if run_mlp and entry["mlp_test_mean"] is not None:
            print(f"[{ds_name}] MLP (1-layer) - Test Mean: {entry['mlp_test_mean']:.4f}, Range: {entry['mlp_test_range']:.4f}, Accs: {entry['mlp_test_accs']}")
        if run_knn and entry["knn_test_mean"] is not None:
            print(f"[{ds_name}] KNN (k=1) - Test Mean: {entry['knn_test_mean']:.4f}, Range: {entry['knn_test_range']:.4f}, Accs: {entry['knn_test_accs']}")
        if run_nc and entry["nc_test_mean"] is not None:
            print(f"[{ds_name}] Nearest Centroid - Test Mean: {entry['nc_test_mean']:.4f}, Range: {entry['nc_test_range']:.4f}, Accs: {entry['nc_test_accs']}")

        results.append(entry)

    # ---------------------------
    # 6. Summary
    # ---------------------------
    def _mean_and_range(values):
        if not values:
            return None, None
        arr = np.asarray(values, dtype=float)
        return float(arr.mean()), float(arr.max() - arr.min())

    def _overall_seed_dataset_stats(accs_key: str):
        """Per-seed independent experiment stats.

        For each seed i:
          - collect dataset accuracies over all datasets (e.g., 128 UCR datasets)
          - compute mean acc across datasets
          - compute median acc across datasets

        Then across seeds:
          - compute mean and range (max-min) for the per-seed dataset-mean acc
          - compute mean and range (max-min) for the per-seed dataset-median acc
        """
        per_seed_means = []
        per_seed_medians = []

        for i, _seed in enumerate(seeds):
            vals = []
            for r in results:
                accs = r.get(accs_key, [])
                if len(accs) > i:
                    vals.append(float(accs[i]))
            if not vals:
                continue
            per_seed_means.append(float(np.mean(vals)))
            per_seed_medians.append(float(np.median(vals)))

        mean_of_means, range_of_means = _mean_and_range(per_seed_means)
        mean_of_medians, range_of_medians = _mean_and_range(per_seed_medians)

        return {
            "per_seed_means": per_seed_means,
            "per_seed_medians": per_seed_medians,
            "mean_of_means": mean_of_means,
            "range_of_means": range_of_means,
            "mean_of_medians": mean_of_medians,
            "range_of_medians": range_of_medians,
        }

    if run_logreg:
        lr_entries = [r for r in results if r["lr_test_mean"] is not None]
        lr_entries.sort(key=lambda x: x["lr_test_mean"])
        logger.info("Classification summary (Logistic Regression) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(lr_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['lr_test_mean']:.4f}, Test Range: {entry['lr_test_range']:.4f}, Accs: {entry['lr_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("lr_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (Logistic Regression):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_rf:
        rf_entries = [r for r in results if r["rf_test_mean"] is not None]
        rf_entries.sort(key=lambda x: x["rf_test_mean"])
        logger.info("\nClassification summary (Random Forest) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(rf_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['rf_test_mean']:.4f}, Test Range: {entry['rf_test_range']:.4f}, Accs: {entry['rf_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("rf_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (Random Forest):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_svm:
        svm_entries = [r for r in results if r["svm_test_mean"] is not None]
        svm_entries.sort(key=lambda x: x["svm_test_mean"])
        logger.info("\nClassification summary (SVM - Linear) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(svm_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['svm_test_mean']:.4f}, Test Range: {entry['svm_test_range']:.4f}, Accs: {entry['svm_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("svm_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (SVM - Linear):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_svm2:
        svm2_entries = [r for r in results if r["svm2_test_mean"] is not None]
        svm2_entries.sort(key=lambda x: x["svm2_test_mean"])
        logger.info("\nClassification summary (SVM v2 - SVC) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(svm2_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['svm2_test_mean']:.4f}, Test Range: {entry['svm2_test_range']:.4f}, Accs: {entry['svm2_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("svm2_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (SVM v2 - SVC):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_mlp:
        mlp_entries = [r for r in results if r["mlp_test_mean"] is not None]
        mlp_entries.sort(key=lambda x: x["mlp_test_mean"])
        logger.info("\nClassification summary (MLP - 1-layer) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(mlp_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['mlp_test_mean']:.4f}, Test Range: {entry['mlp_test_range']:.4f}, Accs: {entry['mlp_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("mlp_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (MLP - 1-layer):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_knn:
        knn_entries = [r for r in results if r["knn_test_mean"] is not None]
        knn_entries.sort(key=lambda x: x["knn_test_mean"])
        logger.info("\nClassification summary (KNN - k=1) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(knn_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['knn_test_mean']:.4f}, Test Range: {entry['knn_test_range']:.4f}, Accs: {entry['knn_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("knn_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (KNN - k=1):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if run_nc:
        nc_entries = [r for r in results if r["nc_test_mean"] is not None]
        nc_entries.sort(key=lambda x: x["nc_test_mean"])
        logger.info("\nClassification summary (Nearest Centroid) sorted by mean test accuracy, worst first:")
        logger.info("Format: Dataset, Train size, Test size, Test Mean, Test Range(max-min), Test Accs(per seed)")

        for idx, entry in enumerate(nc_entries, start=1):
            logger.info(
                f"Rank {idx}: Dataset: {entry['dataset']}, Train size: {entry['train_size']}, Test size: {entry['test_size']}, "
                f"Test Mean: {entry['nc_test_mean']:.4f}, Test Range: {entry['nc_test_range']:.4f}, Accs: {entry['nc_test_accs']}"
            )

        stats = _overall_seed_dataset_stats("nc_test_accs")
        if stats["mean_of_means"] is not None:
            logger.info("\nOverall stats over datasets per seed (Nearest Centroid):")
            logger.info(f"Seeds: {seeds}")
            logger.info(f"Per-seed dataset-mean acc: {[round(x, 6) for x in stats['per_seed_means']]}" )
            logger.info(f"Mean over seeds (dataset-mean): {stats['mean_of_means']:.4f}")
            logger.info(f"Range over seeds (dataset-mean, max-min): {stats['range_of_means']:.4f}")
            logger.info(f"Per-seed dataset-median acc: {[round(x, 6) for x in stats['per_seed_medians']]}" )
            logger.info(f"Mean over seeds (dataset-median): {stats['mean_of_medians']:.4f}")
            logger.info(f"Range over seeds (dataset-median, max-min): {stats['range_of_medians']:.4f}")

    if runtime_records:
        logger.info("\nRuntime summary means over dataset x seed records:")
        print("\n[RuntimeSummary] Per-classifier means over dataset x seed records")
        for classifier_key in active_classifier_keys:
            classifier_name = classifier_display_names[classifier_key]
            classifier_records = [r for r in runtime_records if r["classifier"] == classifier_name]
            if not classifier_records:
                continue
            summary = {
                "mean_acc": _safe_float_mean([r["acc"] for r in classifier_records]),
                "mean_encoder_total_ms": _safe_float_mean([r["encoder_total_ms"] for r in classifier_records]),
                "mean_classifier_fitting_time_ms": _safe_float_mean([r["classifier_fitting_time_ms"] for r in classifier_records]),
                "mean_prediction_only_total_ms": _safe_float_mean([r["prediction_only_total_ms"] for r in classifier_records]),
                "mean_end_to_end_total_ms": _safe_float_mean([r["end_to_end_total_ms"] for r in classifier_records]),
                "mean_single_query_latency_ms": _safe_float_mean([r["single_query_latency_ms"] for r in classifier_records]),
                "mean_amortized_latency_ms_per_query": _safe_float_mean([r["amortized_latency_ms_per_query"] for r in classifier_records]),
                "mean_throughput_qps": _safe_float_mean([r["throughput_qps"] for r in classifier_records]),
                "mean_peak_gpu_mem_mb": _safe_float_mean([r["peak_gpu_mem_mb"] for r in classifier_records]),
            }
            mean_acc_str = "null" if summary["mean_acc"] is None else f"{summary['mean_acc']:.4f}"
            summary_msg = (
                f"[RuntimeSummary] {classifier_name}: "
                f"mean_acc={mean_acc_str}, "
                f"mean_encoder_total_ms={summary['mean_encoder_total_ms']:.4f}, "
                f"mean_classifier_fitting_time_ms={summary['mean_classifier_fitting_time_ms']:.4f}, "
                f"mean_prediction_only_total_ms={summary['mean_prediction_only_total_ms']:.4f}, "
                f"mean_end_to_end_total_ms={summary['mean_end_to_end_total_ms']:.4f}, "
                f"mean_single_query_latency_ms={summary['mean_single_query_latency_ms']:.4f}, "
                f"mean_amortized_latency_ms_per_query={summary['mean_amortized_latency_ms_per_query']:.4f}, "
                f"mean_throughput_qps={summary['mean_throughput_qps']:.4f}, "
                f"mean_peak_gpu_mem_mb={summary['mean_peak_gpu_mem_mb']:.4f}"
            )
            print(summary_msg)
            logger.info(summary_msg)

    if args.save_metrics_csv is not None and runtime_records:
        _save_records_csv(args.save_metrics_csv, runtime_records, METRIC_FIELD_ORDER)
        logger.info(f"Saved metrics CSV to {args.save_metrics_csv}")

    if not results:
        logger.warning("No valid datasets to compute accuracy.")
