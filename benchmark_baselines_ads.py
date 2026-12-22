#!/usr/bin/env python3
"""
benchmark_baselines_ads.py
==========================
VLDB Applied Data Science (ADS) Baseline Comparison:
Compares StreamingBloomTreeBatched (C++ RCU + selectCandidatesBatch) against
industry-standard Python/Parquet query engines on MS MARCO Workload W2:
  1. StreamingBloomTreeBatched (ours)
  2. PyArrow Dataset Pushdown (pyarrow.dataset + compute.isin)
  3. DuckDB In-Process Parquet Engine (duckdb.sql)

Measures:
  - Index Build Time (ms) & Memory Footprint (MB)
  - Batch Hydration Latency: p50, p95, p99 (ms) & Throughput (QPS)
  - Exact Recall (%)
  - Projected Cloud Object Storage (S3/MinIO) Latency under simulated GET RTT
"""

import argparse
import ctypes
import gc
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False


def get_rss_mb() -> float:
    """Returns current process Resident Set Size (RSS) in MiB via /proc/self/statm."""
    with open("/proc/self/statm", "r") as f:
        rss_pages = int(f.read().split()[1])
    return (rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)


def detect_schema(parquet_path: str) -> Tuple[str, str, int]:
    """Auto-detects ID column, embedding column, and vector dimension."""
    pf = pq.ParquetFile(parquet_path)
    schema = pf.schema_arrow
    id_col = None
    emb_col = None
    emb_dim = 128

    for field in schema:
        if pa.types.is_integer(field.type) and id_col is None:
            id_col = field.name
        elif (
            pa.types.is_list(field.type)
            or pa.types.is_large_list(field.type)
            or pa.types.is_fixed_size_list(field.type)
        ):
            emb_col = field.name
            if pa.types.is_fixed_size_list(field.type):
                emb_dim = field.type.list_size

    if id_col is None or emb_col is None:
        raise ValueError(f"Could not detect id/embedding columns in schema: {schema}")

    if not pa.types.is_fixed_size_list(schema.field(emb_col).type):
        sample = pf.read_row_group(0, columns=[emb_col])[emb_col][0].as_py()
        emb_dim = len(sample)

    return id_col, emb_col, emb_dim


# =====================================================================
# 1. Ours: StreamingBloomTreeBatched (C++ RCU + selectCandidatesBatch)
# =====================================================================
class BloomTreeEngine:
    def __init__(
        self,
        lib_path: str,
        parquet_path: str,
        id_col: str,
        emb_col: str,
        warm_threshold: int = 64,
        bf: int = 16,
    ):
        self.parquet_path = parquet_path
        self.id_col = id_col
        self.emb_col = emb_col
        self.pf = pq.ParquetFile(parquet_path)
        self.num_rgs = self.pf.num_row_groups

        self.lib = ctypes.CDLL(lib_path)
        self._bind_c_api()

        self.handle = self.lib.streaming_bloom_create(
            parquet_path.encode("utf-8"),
            id_col.encode("utf-8"),
            ctypes.c_int(warm_threshold),
            ctypes.c_int(bf),
        )
        if not self.handle:
            raise RuntimeError("Failed to initialize StreamingBloomSelector")

        # Register all Row Groups into the Hot-Warm-Cold index
        for rg in range(self.num_rgs):
            self.lib.streaming_bloom_on_rg_closed(self.handle, ctypes.c_int(rg))

        # Flush remaining Warm RGs into the Cold RCU tree for deterministic benchmarking
        self.lib.streaming_bloom_flush_sync(self.handle)

    def _bind_c_api(self):
        self.lib.streaming_bloom_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.streaming_bloom_create.restype = ctypes.c_void_p

        self.lib.streaming_bloom_destroy.argtypes = [ctypes.c_void_p]
        self.lib.streaming_bloom_destroy.restype = None

        self.lib.streaming_bloom_on_rg_closed.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.streaming_bloom_on_rg_closed.restype = None

        self.lib.streaming_bloom_flush_sync.argtypes = [ctypes.c_void_p]
        self.lib.streaming_bloom_flush_sync.restype = None

        self.lib.streaming_bloom_query_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        self.lib.streaming_bloom_query_batch.restype = ctypes.c_int

    def query_batch(
        self, keys: np.ndarray, s3_rtt_sec: float = 0.0
    ) -> Tuple[torch.Tensor, int, int]:
        keys_c = np.ascontiguousarray(keys, dtype=np.int64)
        out_rgs = np.empty(self.num_rgs, dtype=np.int32)

        n_cand = self.lib.streaming_bloom_query_batch(
            self.handle,
            keys_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.c_int(len(keys_c)),
            out_rgs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.c_int(self.num_rgs),
        )
        cand_rgs = out_rgs[:n_cand].tolist()
        if not cand_rgs:
            return torch.empty((0, 0), dtype=torch.float32), 0, 0

        # Simulate remote object storage GET round-trips for candidate Row Groups
        if s3_rtt_sec > 0.0:
            time.sleep(len(cand_rgs) * s3_rtt_sec)

        table = self.pf.read_row_groups(cand_rgs, columns=[self.id_col, self.emb_col])
        mask = pc.is_in(table[self.id_col], value_set=pa.array(keys_c))
        filtered = table.filter(mask)

        if filtered.num_rows == 0:
            return torch.empty((0, 0), dtype=torch.float32), 0, len(cand_rgs)

        emb_col = filtered[self.emb_col].combine_chunks()
        if pa.types.is_fixed_size_list(emb_col.type):
            dim = emb_col.type.list_size
            flat = emb_col.values.to_numpy(zero_copy_only=False)
            mat = flat.reshape(-1, dim)
        else:
            mat = np.vstack(emb_col.to_pylist()).astype(np.float32)

        return torch.from_numpy(mat), filtered.num_rows, len(cand_rgs)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.streaming_bloom_destroy(self.handle)
            self.handle = None


# =====================================================================
# 2. Baseline A: PyArrow Dataset Pushdown
# =====================================================================
class PyArrowDatasetEngine:
    def __init__(self, parquet_path: str, id_col: str, emb_col: str):
        self.parquet_path = parquet_path
        self.id_col = id_col
        self.emb_col = emb_col
        self.num_rgs = pq.ParquetFile(parquet_path).num_row_groups
        self.dataset = ds.dataset(parquet_path, format="parquet")

    def query_batch(
        self, keys: np.ndarray, s3_rtt_sec: float = 0.0
    ) -> Tuple[torch.Tensor, int]:
        if s3_rtt_sec > 0.0:
            time.sleep(self.num_rgs * s3_rtt_sec)

        filt = pc.field(self.id_col).isin(pa.array(keys))
        table = self.dataset.to_table(columns=[self.id_col, self.emb_col], filter=filt)

        if table.num_rows == 0:
            return torch.empty((0, 0), dtype=torch.float32), 0

        emb_col = table[self.emb_col].combine_chunks()
        if pa.types.is_fixed_size_list(emb_col.type):
            dim = emb_col.type.list_size
            flat = emb_col.values.to_numpy(zero_copy_only=False)
            mat = flat.reshape(-1, dim)
        else:
            mat = np.vstack(emb_col.to_pylist()).astype(np.float32)

        return torch.from_numpy(mat), table.num_rows


# =====================================================================
# 3. Baseline B: DuckDB In-Process SQL Engine
# =====================================================================
class DuckDBEngine:
    def __init__(self, parquet_path: str, id_col: str, emb_col: str, threads: int = 4):
        if not HAS_DUCKDB:
            raise RuntimeError("duckdb is not installed. Run: pip install duckdb")
        self.parquet_path = parquet_path
        self.id_col = id_col
        self.emb_col = emb_col
        self.num_rgs = pq.ParquetFile(parquet_path).num_row_groups
        self.con = duckdb.connect(database=":memory:")
        self.con.execute(f"PRAGMA threads={threads};")

    def query_batch(
        self, keys: np.ndarray, s3_rtt_sec: float = 0.0
    ) -> Tuple[torch.Tensor, int]:
        if s3_rtt_sec > 0.0:
            time.sleep(self.num_rgs * s3_rtt_sec)

        keys_arrow = pa.table({self.id_col: pa.array(keys, type=pa.int64())})
        self.con.register("q_keys", keys_arrow)
        query = f"""
            SELECT p.{self.emb_col}
            FROM parquet_scan('{self.parquet_path}') p
            SEMI JOIN q_keys q ON p.{self.id_col} = q.{self.id_col}
        """
        res = self.con.execute(query).fetchnumpy()
        arr = res[self.emb_col]
        if len(arr) == 0:
            return torch.empty((0, 0), dtype=torch.float32), 0

        mat = np.vstack(arr).astype(np.float32)
        return torch.from_numpy(mat), len(arr)

    def close(self):
        self.con.close()


# =====================================================================
# Workload Generator & Benchmark Runner
# =====================================================================
def sample_workloads(
    parquet_path: str,
    id_col: str,
    num_batches: int = 100,
    batch_keys: int = 128,
    negative_ratio: float = 0.0,
    seed: int = 42,
) -> List[Tuple[np.ndarray, int]]:
    """Generates reproducible RAG hydration batches (B=16 queries * k=8 docs = 128 keys)."""
    rng = np.random.default_rng(seed)
    pf = pq.ParquetFile(parquet_path)
    all_ids = pf.read(columns=[id_col])[id_col].to_numpy()
    max_id = int(all_ids.max())

    workloads = []
    n_pos = int(batch_keys * (1.0 - negative_ratio))
    n_neg = batch_keys - n_pos

    for _ in range(num_batches):
        pos_keys = rng.choice(all_ids, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=np.int64)
        if n_neg > 0:
            neg_keys = rng.integers(max_id + 10_000, max_id + 10_000_000, size=n_neg, dtype=np.int64)
            keys = np.concatenate([pos_keys, neg_keys])
        else:
            keys = pos_keys
        rng.shuffle(keys)
        workloads.append((keys.astype(np.int64), n_pos))

    return workloads


def summarize_latencies(latencies_ms: List[float], total_queries_per_batch: int) -> Dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_sec = float(np.mean(arr)) / 1000.0
    qps = (total_queries_per_batch / mean_sec) if mean_sec > 0 else 0.0
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "qps": qps,
    }


def run_benchmark(args):
    id_col, emb_col, dim = detect_schema(args.parquet)
    pf = pq.ParquetFile(args.parquet)
    print(f"==================================================================")
    print(f"VLDB ADS Baseline Benchmark | Dataset: {args.parquet}")
    print(f"Schema: id='{id_col}', emb='{emb_col}' (dim={dim}) | RowGroups={pf.num_row_groups} | Rows={pf.metadata.num_rows:,}")
    print(f"Workload: {args.batches} batches x {args.batch_keys} keys (B=16 queries, k=8) | NegRatio={args.neg_ratio:.0%}")
    print(f"==================================================================\n")

    workloads = sample_workloads(
        args.parquet,
        id_col,
        num_batches=args.batches,
        batch_keys=args.batch_keys,
        negative_ratio=args.neg_ratio,
    )

    results = {}

    # -----------------------------------------------------------------
    # 1. Evaluate StreamingBloomTreeBatched
    # -----------------------------------------------------------------
    gc.collect()
    rss_before = get_rss_mb()
    t0 = time.perf_counter()
    bt_engine = BloomTreeEngine(
        lib_path=args.lib,
        parquet_path=args.parquet,
        id_col=id_col,
        emb_col=emb_col,
        warm_threshold=args.warm_threshold,
        bf=16,
    )
    bt_build_ms = (time.perf_counter() - t0) * 1000.0
    bt_rss_delta = max(0.0, get_rss_mb() - rss_before)

    for keys, _ in workloads[:5]:
        bt_engine.query_batch(keys)

    bt_latencies = []
    bt_found, bt_expected = 0, 0
    cand_rg_counts = []
    for keys, expected in workloads:
        t_start = time.perf_counter()
        _, found, n_cands = bt_engine.query_batch(keys, s3_rtt_sec=args.s3_rtt_ms / 1000.0)
        bt_latencies.append((time.perf_counter() - t_start) * 1000.0)
        bt_found += found
        bt_expected += expected
        cand_rg_counts.append(n_cands)

    bt_stats = summarize_latencies(bt_latencies, total_queries_per_batch=16)
    bt_stats["build_ms"] = bt_build_ms
    bt_stats["mem_mb"] = bt_rss_delta
    bt_stats["recall"] = (bt_found / bt_expected * 100.0) if bt_expected > 0 else 100.0
    bt_stats["avg_rgs"] = float(np.mean(cand_rg_counts))
    results["BloomTree (Ours)"] = bt_stats
    bt_engine.close()

    # -----------------------------------------------------------------
    # 2. Evaluate PyArrow Dataset Pushdown
    # -----------------------------------------------------------------
    gc.collect()
    rss_before = get_rss_mb()
    t0 = time.perf_counter()
    pa_engine = PyArrowDatasetEngine(args.parquet, id_col, emb_col)
    pa_build_ms = (time.perf_counter() - t0) * 1000.0
    pa_rss_delta = max(0.0, get_rss_mb() - rss_before)

    for keys, _ in workloads[:5]:
        pa_engine.query_batch(keys)

    pa_latencies = []
    pa_found, pa_expected = 0, 0
    for keys, expected in workloads:
        t_start = time.perf_counter()
        _, found = pa_engine.query_batch(keys, s3_rtt_sec=args.s3_rtt_ms / 1000.0)
        pa_latencies.append((time.perf_counter() - t_start) * 1000.0)
        pa_found += found
        pa_expected += expected

    pa_stats = summarize_latencies(pa_latencies, total_queries_per_batch=16)
    pa_stats["build_ms"] = pa_build_ms
    pa_stats["mem_mb"] = pa_rss_delta
    pa_stats["recall"] = (pa_found / pa_expected * 100.0) if pa_expected > 0 else 100.0
    pa_stats["avg_rgs"] = float(pf.num_row_groups)
    results["PyArrow Dataset"] = pa_stats

    # -----------------------------------------------------------------
    # 3. Evaluate DuckDB
    # -----------------------------------------------------------------
    if HAS_DUCKDB:
        gc.collect()
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        db_engine = DuckDBEngine(args.parquet, id_col, emb_col, threads=args.threads)
        db_build_ms = (time.perf_counter() - t0) * 1000.0
        db_rss_delta = max(0.0, get_rss_mb() - rss_before)

        for keys, _ in workloads[:5]:
            db_engine.query_batch(keys)

        db_latencies = []
        db_found, db_expected = 0, 0
        for keys, expected in workloads:
            t_start = time.perf_counter()
            _, found = db_engine.query_batch(keys, s3_rtt_sec=args.s3_rtt_ms / 1000.0)
            db_latencies.append((time.perf_counter() - t_start) * 1000.0)
            db_found += found
            db_expected += expected

        db_stats = summarize_latencies(db_latencies, total_queries_per_batch=16)
        db_stats["build_ms"] = db_build_ms
        db_stats["mem_mb"] = db_rss_delta
        db_stats["recall"] = (db_found / db_expected * 100.0) if db_expected > 0 else 100.0
        db_stats["avg_rgs"] = float(pf.num_row_groups)
        results["DuckDB (SQL)"] = db_stats
        db_engine.close()
    else:
        print("[WARNING] duckdb module not found. Install via `pip install duckdb` to include DuckDB.\n")

    # -----------------------------------------------------------------
    # Print Markdown & LaTeX Summary Table
    # -----------------------------------------------------------------
    header = f"{'Engine':<20} | {'Build(ms)':>9} | {'Avg RGs':>8} | {'p50(ms)':>8} | {'p95(ms)':>8} | {'p99(ms)':>8} | {'QPS':>7} | {'Recall':>7}"
    print(header)
    print("-" * len(header))
    for name, st in results.items():
        print(
            f"{name:<20} | {st['build_ms']:>9.2f} | {st['avg_rgs']:>8.1f} | "
            f"{st['p50']:>8.2f} | {st['p95']:>8.2f} | {st['p99']:>8.2f} | "
            f"{st['qps']:>7.1f} | {st['recall']:>6.2f}%"
        )

    print("\n--- Speedups (p50 latency) ---")
    bt_p50 = results["BloomTree (Ours)"]["p50"]
    for name, st in results.items():
        if name != "BloomTree (Ours)":
            print(f"BloomTree vs. {name:<16}: {st['p50'] / bt_p50:.2f}x faster")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLDB ADS Baseline Benchmark on MS MARCO W2")
    parser.add_argument("--parquet", type=str, default="./w2_msmarco_dispersed_fpp0p0001.parquet")
    parser.add_argument("--lib", type=str, default="./build/libstreaming_bloom.so")
    parser.add_argument("--batches", type=int, default=100, help="Number of evaluation batches")
    parser.add_argument("--batch-keys", type=int, default=128, help="Keys per batch (e.g., B=16 * k=8)")
    parser.add_argument("--neg-ratio", type=float, default=0.0, help="Fraction of absent keys (0.0 to 1.0)")
    parser.add_argument("--warm-threshold", type=int, default=64, help="Hot-Warm-Cold compaction threshold")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB worker threads")
    parser.add_argument("--s3-rtt-ms", type=float, default=0.0, help="Simulated S3 GET RTT per Row Group (ms)")
    args = parser.parse_args()

    run_benchmark(args)