import ctypes
import os
import threading
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn


class StreamingPyBloomTree:
    def __init__(self, lib_path: str, parquet_path: str, id_col: str, emb_col: str,
                 warm_threshold: int = 64, bf: int = 16):
        self.lib = ctypes.CDLL(os.path.abspath(lib_path))

        self.lib.streaming_bloom_create.restype = ctypes.c_void_p
        self.lib.streaming_bloom_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int
        ]
        self.lib.streaming_bloom_on_rg_closed.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.streaming_bloom_flush_sync.argtypes = [ctypes.c_void_p]
        self.lib.streaming_bloom_query_batch.restype = ctypes.c_int
        self.lib.streaming_bloom_query_batch.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
            ctypes.c_int,
        ]
        self.lib.streaming_bloom_rebuild_count.restype = ctypes.c_uint64
        self.lib.streaming_bloom_rebuild_count.argtypes = [ctypes.c_void_p]
        self.lib.streaming_bloom_destroy.argtypes = [ctypes.c_void_p]

        self.id_col = id_col
        self.emb_col = emb_col
        self.pf = pq.ParquetFile(parquet_path)
        self.num_rgs = self.pf.num_row_groups
        self.handle = self.lib.streaming_bloom_create(
            parquet_path.encode("utf-8"), id_col.encode("utf-8"), warm_threshold, bf
        )
        if not self.handle:
            raise RuntimeError(f"Failed to initialize StreamingBloomSelector for {parquet_path}")
        self._out_buf = np.empty(self.num_rgs, dtype=np.int32)

    def on_rg_closed(self, rg_idx: int):
        self.lib.streaming_bloom_on_rg_closed(self.handle, rg_idx)

    def rebuild_count(self) -> int:
        return int(self.lib.streaming_bloom_rebuild_count(self.handle))

    def select_row_groups(self, keys: np.ndarray) -> list[int]:
        keys_c = np.ascontiguousarray(keys, dtype=np.int64)
        cnt = self.lib.streaming_bloom_query_batch(
            self.handle, keys_c, len(keys_c), self._out_buf, self.num_rgs
        )
        return self._out_buf[:cnt].tolist()

    def fetch_embeddings(self, keys: np.ndarray) -> torch.Tensor:
        rgs = self.select_row_groups(keys)
        if not rgs:
            return torch.empty((0, 0))
        tbl = self.pf.read_row_groups(rgs, columns=[self.id_col, self.emb_col])
        mask = pc.is_in(tbl[self.id_col], value_set=pa.array(keys))
        filtered = tbl.filter(mask)
        if filtered.num_rows == 0:
            return torch.empty((0, 0))
        arr = np.stack(filtered[self.emb_col].to_pylist()).astype(np.float32)
        return torch.from_numpy(arr)

    def close(self):
        if self.handle:
            self.lib.streaming_bloom_destroy(self.handle)
            self.handle = None


def detect_schema_columns(parquet_path: str) -> tuple[str, str, int]:
    """Automatycznie wykrywa kolumnę ID (int64) oraz kolumnę embeddingów/wektorów."""
    pf = pq.ParquetFile(parquet_path)
    schema = pf.schema_arrow
    id_col = None
    emb_col = None

    for field in schema:
        if id_col is None and (pa.types.is_int64(field.type) or pa.types.is_int32(field.type)):
            id_col = field.name
        if emb_col is None and (pa.types.is_list(field.type) or pa.types.is_fixed_size_list(field.type)):
            emb_col = field.name

    if not id_col or not emb_col:
        raise ValueError(f"Nie wykryto automatycznie kolumn int64 + list w schemacie: {schema}")

    sample_emb = pf.read_row_group(0, columns=[emb_col])[emb_col][0].as_py()
    return id_col, emb_col, len(sample_emb)


def preload_rg_keys(parquet_path: str, id_col: str, max_rgs: int) -> list[np.ndarray]:
    pf = pq.ParquetFile(parquet_path)
    n = min(pf.num_row_groups, max_rgs)
    return [pf.read_row_group(i, columns=[id_col])[id_col].to_numpy() for i in range(n)]


def baseline_pyarrow_fetch(pf: pq.ParquetFile, active_rgs: list[int],
                           id_col: str, emb_col: str, keys: np.ndarray) -> torch.Tensor:
    """Skanuje aktywne RG (odpowiednik PyArrow / brak hierarchicznego drzewa Blooma)."""
    tbl = pf.read_row_groups(active_rgs, columns=[id_col, emb_col])
    mask = pc.is_in(tbl[id_col], value_set=pa.array(keys))
    filtered = tbl.filter(mask)
    arr = np.stack(filtered[emb_col].to_pylist()).astype(np.float32)
    return torch.from_numpy(arr)


# ==============================================================================
# EKSPERYMENT A: Live RAG (współbieżna ingestia RG + serwowanie batchy B=16, k=8)
# ==============================================================================
def run_live_rag_experiment(lib_path: str, parquet_path: str, id_col: str, emb_col: str,
                            total_rgs: int = 1000):
    print("\n--- Uruchamianie Eksperymentu A: Live RAG (Concurrent Ingestion + Serving) ---")
    pf = pq.ParquetFile(parquet_path)
    total_rgs = min(total_rgs, pf.num_row_groups)
    rg_keys = preload_rg_keys(parquet_path, id_col, total_rgs)
    warm_start = min(200, total_rgs // 4)

    tree = StreamingPyBloomTree(lib_path, parquet_path, id_col, emb_col, warm_threshold=64, bf=16)
    for rg in range(warm_start):
        tree.on_rg_closed(rg)

    visible_rgs = warm_start
    lock = threading.Lock()
    stop_flag = threading.Event()

    def writer_worker():
        nonlocal visible_rgs
        for rg in range(warm_start, total_rgs):
            if stop_flag.is_set():
                break
            tree.on_rg_closed(rg)
            with lock:
                visible_rgs = rg + 1
            time.sleep(0.005)

    writer = threading.Thread(target=writer_worker, daemon=True)
    writer.start()

    rng = np.random.default_rng(42)
    bt_latencies_ms = []
    recalls = []
    saved_queries = []
    num_batches = 100

    for _ in range(num_batches):
        with lock:
            cur_max_rg = visible_rgs

        # 75% kluczy z Cold (starsze RG), 25% ze świeżo dopisanych Warm (ostatnie 32 RG)
        cold_rgs = rng.integers(0, max(1, cur_max_rg - 32), size=96)
        warm_rgs = rng.integers(max(0, cur_max_rg - 32), cur_max_rg, size=32)
        sampled_rgs = np.concatenate([cold_rgs, warm_rgs])

        query_ids = np.unique([rng.choice(rg_keys[r]) for r in sampled_rgs])
        saved_queries.append((cur_max_rg, query_ids))

        t0 = time.perf_counter()
        emb = tree.fetch_embeddings(query_ids)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        bt_latencies_ms.append(dt_ms)
        recalls.append(emb.shape[0] / len(query_ids))
        time.sleep(0.015)

    stop_flag.set()
    writer.join()
    rebuilds = tree.rebuild_count()
    tree.close()

    # Pomiar baseline (Full Scan aktywnych RG) na próbce 15 zapytań
    base_latencies_ms = []
    for cur_max_rg, query_ids in saved_queries[::7]:
        t0 = time.perf_counter()
        _ = baseline_pyarrow_fetch(pf, list(range(cur_max_rg)), id_col, emb_col, query_ids)
        base_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = np.percentile(bt_latencies_ms, 50)
    p95 = np.percentile(bt_latencies_ms, 95)
    p99 = np.percentile(bt_latencies_ms, 99)
    base_p50 = np.percentile(base_latencies_ms, 50)
    qps = (16.0 * 1000.0) / np.mean(bt_latencies_ms)

    print(f"[Live RAG] Rebuilds in background: {rebuilds}")
    print(f"[Live RAG - StreamingBloomTreeBatched] "
          f"p50={p50:.2f} ms | p95={p95:.2f} ms | p99={p99:.2f} ms | "
          f"QPS={qps:.1f} | Recall={np.mean(recalls)*100:.2f}%")
    print(f"[Live RAG - Full Scan Baseline]        "
          f"p50={base_p50:.2f} ms | Speedup={base_p50 / p50:.2f}x")


# ==============================================================================
# EKSPERYMENT B: Online Continual Learning (Experience Replay M=128)
# ==============================================================================
def run_continual_learning_experiment(lib_path: str, parquet_path: str,
                                      id_col: str, emb_col: str, dim: int,
                                      steps: int = 300):
    print("\n--- Uruchamianie Eksperymentu B: Online Continual Learning (Experience Replay) ---")
    pf = pq.ParquetFile(parquet_path)
    start_rgs = min(100, pf.num_row_groups // 4)
    steps = min(steps, pf.num_row_groups - start_rgs)
    rg_keys = preload_rg_keys(parquet_path, id_col, start_rgs + steps)

    model = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    tree = StreamingPyBloomTree(lib_path, parquet_path, id_col, emb_col, warm_threshold=64, bf=16)
    for rg in range(start_rgs):
        tree.on_rg_closed(rg)

    rng = np.random.default_rng(123)
    io_times_ms, compute_times_ms = [], []

    for step in range(steps):
        cur_rg = start_rgs + step
        tree.on_rg_closed(cur_rg)

        replay_rgs = rng.integers(0, cur_rg + 1, size=128)
        replay_ids = np.unique([rng.choice(rg_keys[r]) for r in replay_rgs])

        t0 = time.perf_counter()
        x = tree.fetch_embeddings(replay_ids)
        t_io = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y = torch.randint(0, 2, (x.shape[0],))
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        t_comp = (time.perf_counter() - t1) * 1000.0

        io_times_ms.append(t_io)
        compute_times_ms.append(t_comp)

    tree.close()

    # Baseline: pełny odczyt rosnącego zbioru na co 15. kroku
    base_io_times_ms = []
    for step in range(0, steps, 15):
        cur_rg = start_rgs + step
        replay_rgs = rng.integers(0, cur_rg + 1, size=128)
        replay_ids = np.unique([rng.choice(rg_keys[r]) for r in replay_rgs])

        t0 = time.perf_counter()
        _ = baseline_pyarrow_fetch(pf, list(range(cur_rg + 1)), id_col, emb_col, replay_ids)
        base_io_times_ms.append((time.perf_counter() - t0) * 1000.0)

    bt_step_p50 = np.percentile(np.array(io_times_ms) + np.array(compute_times_ms), 50)
    bt_step_p99 = np.percentile(np.array(io_times_ms) + np.array(compute_times_ms), 99)
    bt_total_s = (sum(io_times_ms) + sum(compute_times_ms)) / 1000.0
    base_est_total_s = (np.mean(base_io_times_ms) * steps + sum(compute_times_ms)) / 1000.0

    print(f"[Continual Learning - {steps} steps] "
          f"Step p50={bt_step_p50:.2f} ms | p99={bt_step_p99:.2f} ms | "
          f"I/O={sum(io_times_ms)/1000.0:.2f}s | End-to-End={bt_total_s:.2f}s")
    print(f"[Continual Learning - Full Scan Est.] "
          f"End-to-End={base_est_total_s:.2f}s | Speedup={base_est_total_s / bt_total_s:.2f}x")


if __name__ == "__main__":
    LIB_PATH = "./build/libstreaming_bloom.so"
    # Podaj ścieżkę do swojego pliku Parquet z MS MARCO (np. data/msmarco_w2.parquet):
    PARQUET_PATH = "./w2_msmarco_dispersed_fpp0p0001.parquet"

    if not os.path.exists(PARQUET_PATH):
        # Automatyczne wyszukanie pierwszego pliku .parquet w katalogu projektu
        candidates = [
            os.path.join(root, f)
            for root, _, files in os.walk(".")
            for f in files if f.endswith(".parquet")
        ]
        if not candidates:
            raise FileNotFoundError("Nie znaleziono pliku .parquet. Ustaw zmienną PARQUET_PATH.")
        PARQUET_PATH = candidates[0]
        print(f"Automatycznie wybrano plik: {PARQUET_PATH}")

    id_col, emb_col, dim = detect_schema_columns(PARQUET_PATH)
    print(f"Wykryto schemat: id_col='{id_col}', emb_col='{emb_col}' (dim={dim})")

    run_live_rag_experiment(LIB_PATH, PARQUET_PATH, id_col, emb_col, total_rgs=1000)
    run_continual_learning_experiment(LIB_PATH, PARQUET_PATH, id_col, emb_col, dim, steps=300)