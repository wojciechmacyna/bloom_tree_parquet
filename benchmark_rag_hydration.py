import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch

from benchmark_finetune_e2e import BloomTreePythonWrapper

PARQUET_FILE = "w2_msmarco_dispersed_fpp0p0001.parquet"
QUERIES_BIN = "queries_present.bin"
BATCH_QUERIES = 16   # 16 jednoczesnych zapytań użytkowników w kolejce inferencji RAG
TOP_K = 8            # top-8 dokumentów na zapytanie -> M = 128 doc_id na batch
NUM_BATCHES = 30     # 30 paczek = 480 zapytań RAG


def run_rag_benchmark(mode: str, query_batches: list[np.ndarray], pool_ids: np.ndarray, pool_embs: torch.Tensor):
    dataset = ds.dataset(PARQUET_FILE, format="parquet")
    bt_wrapper = BloomTreePythonWrapper(PARQUET_FILE) if mode == "BloomTreeBatched" else None

    latencies_ms = []
    for q_embs in query_batches:
        t0 = time.perf_counter()

        # 1. Symulacja wyszukiwania ANN (HNSW/FAISS) w RAM -> zwraca top-K doc_id
        with torch.no_grad():
            scores = q_embs @ pool_embs.T
            top_idx = torch.topk(scores, k=TOP_K, dim=-1).indices.numpy()
        retrieved_ids = np.unique(pool_ids[top_idx.reshape(-1)])

        # 2. RAG Hydration: pobranie pełnych rekordów (payload/embedding) z Parquet
        if mode == "FullParquetScan":
            tbl = dataset.to_table(columns=["doc_id", "embedding"])
            tbl = tbl.filter(pc.is_in(tbl["doc_id"], value_set=pa.array(retrieved_ids)))
            _ = tbl["embedding"].to_pylist()
        elif mode == "PyArrowFlatBloom":
            tbl = dataset.to_table(
                columns=["doc_id", "embedding"],
                filter=pc.field("doc_id").isin(retrieved_ids.tolist()),
            )
            _ = tbl["embedding"].to_pylist()
        else:  # BloomTreeBatched
            _ = bt_wrapper.fetch_batch(retrieved_ids)

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if bt_wrapper:
        bt_wrapper.close()

    lat = np.array(latencies_ms)
    qps = (BATCH_QUERIES * 1000.0) / lat.mean()
    print(f"[{mode:18s}] p50: {np.percentile(lat, 50):6.1f} ms | p95: {np.percentile(lat, 95):6.1f} ms | Throughput: {qps:6.1f} queries/s")


def main():
    all_ids = np.fromfile(QUERIES_BIN, dtype=np.int64)
    bt = BloomTreePythonWrapper(PARQUET_FILE)
    pool_map = bt.fetch_batch(all_ids[:2048])
    bt.close()

    pool_ids = np.array(list(pool_map.keys()), dtype=np.int64)
    pool_embs = torch.nn.functional.normalize(
        torch.stack([pool_map[int(i)] for i in pool_ids]), p=2, dim=-1
    )

    rng = np.random.default_rng(42)
    query_batches = []
    for _ in range(NUM_BATCHES):
        idx = rng.choice(len(pool_ids), size=BATCH_QUERIES, replace=False)
        noise = 0.1 * torch.randn_like(pool_embs[idx])
        q = torch.nn.functional.normalize(pool_embs[idx] + noise, p=2, dim=-1)
        query_batches.append(q)

    for mode in ["FullParquetScan", "PyArrowFlatBloom", "BloomTreeBatched"]:
        run_rag_benchmark(mode, query_batches, pool_ids, pool_embs)


if __name__ == "__main__":
    main()