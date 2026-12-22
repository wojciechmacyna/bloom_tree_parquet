import ctypes
import time
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F

PARQUET_FILE = "w2_msmarco_dispersed_fpp0p0001.parquet"
QUERIES_BIN = "queries_present.bin"
LIB_PATH = "./build/libstreaming_bloom.so"
BATCH_QUERIES = 32   # 32 zapytania * (1 pos + 3 hard neg) = 128 doc_id na krok
NEG_PER_QUERY = 3
EPOCHS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BloomTreePythonWrapper:
    def __init__(self, parquet_path: str, column: str = "doc_id", branching: int = 16):
        self.lib = ctypes.CDLL(LIB_PATH)
        self.lib.bt_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.bt_create.restype = ctypes.c_void_p
        self.lib.bt_select_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ]
        self.lib.bt_select_batch.restype = ctypes.c_int
        self.lib.bt_destroy.argtypes = [ctypes.c_void_p]

        self.handle = self.lib.bt_create(parquet_path.encode(), column.encode(), branching)
        self.pq_file = pq.ParquetFile(parquet_path)

    def fetch_batch(self, doc_ids: np.ndarray) -> dict[int, torch.Tensor]:
        ids_c = np.ascontiguousarray(doc_ids, dtype=np.int64)
        out_ptr = ctypes.POINTER(ctypes.c_int)()
        n_rgs = self.lib.bt_select_batch(
            self.handle,
            ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(ids_c),
            ctypes.byref(out_ptr),
        )
        rgs = np.ctypeslib.as_array(out_ptr, shape=(n_rgs,)).tolist() if n_rgs > 0 else []
        if not rgs:
            return {}
        table = self.pq_file.read_row_groups(rgs, columns=["doc_id", "embedding"])
        mask = pc.is_in(table["doc_id"], value_set=pa.array(ids_c))
        filtered = table.filter(mask)
        ids = filtered["doc_id"].to_numpy()
        embs = torch.tensor(filtered["embedding"].to_pylist(), dtype=torch.float32)
        return {int(k): v for k, v in zip(ids, embs)}

    def close(self):
        if self.handle:
            self.lib.bt_destroy(self.handle)
            self.handle = None


class DualEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


def run_finetuning(mode: str, base_weights: dict, train_ids: np.ndarray, pool_ids: np.ndarray, pool_embs: torch.Tensor):
    dataset = ds.dataset(PARQUET_FILE, format="parquet")
    bt_wrapper = BloomTreePythonWrapper(PARQUET_FILE) if mode == "BloomTreeBatched" else None

    model = DualEncoder(pool_embs.shape[1]).to(DEVICE)
    model.load_state_dict(base_weights)  # Identyczny punkt startowy dla każdej metody
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    id_to_idx = {int(doc_id): i for i, doc_id in enumerate(pool_ids)}
    train_embs = torch.stack([pool_embs[id_to_idx[int(i)]] for i in train_ids])

    total_io_s = 0.0
    total_compute_s = 0.0
    final_loss = 0.0

    for epoch in range(1, EPOCHS + 1):
        # 1. Wybór hard negatives na początku epoki
        model.eval()
        with torch.no_grad():
            scores = model(train_embs.to(DEVICE)) @ model(pool_embs.to(DEVICE)).T
            top_idx = torch.topk(scores, k=NEG_PER_QUERY + 1, dim=-1).indices.cpu().numpy()

        hard_negs = [
            [int(pool_ids[idx]) for idx in top_idx[i] if pool_ids[idx] != pos_id][:NEG_PER_QUERY]
            for i, pos_id in enumerate(train_ids)
        ]

        # 2. Pętla treningowa po mini-batchach
        model.train()
        epoch_loss = 0.0
        steps = 0

        for start in range(0, len(train_ids), BATCH_QUERIES):
            b_pos = train_ids[start : start + BATCH_QUERIES]
            b_negs = hard_negs[start : start + BATCH_QUERIES]
            if len(b_pos) < BATCH_QUERIES:
                continue

            batch_doc_ids = np.unique(np.concatenate([b_pos, np.array([n for s in b_negs for n in s], dtype=np.int64)]))

           # Faza A: Odczyt danych z Parquet
            t_io0 = time.perf_counter()
            if mode == "FullParquetScan":
                tbl = dataset.to_table(columns=["doc_id", "embedding"])
                tbl = tbl.filter(pc.is_in(tbl["doc_id"], value_set=pa.array(batch_doc_ids)))
                fetched = {int(k): v for k, v in zip(tbl["doc_id"].to_numpy(), torch.tensor(tbl["embedding"].to_pylist(), dtype=torch.float32))}
            elif mode == "PyArrowFlatBloom":
                tbl = dataset.to_table(columns=["doc_id", "embedding"], filter=pc.field("doc_id").isin(batch_doc_ids.tolist()))
                fetched = {int(k): v for k, v in zip(tbl["doc_id"].to_numpy(), torch.tensor(tbl["embedding"].to_pylist(), dtype=torch.float32))}
            else:  # BloomTreeBatched
                fetched = bt_wrapper.fetch_batch(batch_doc_ids)
            total_io_s += time.perf_counter() - t_io0

            
            # Faza B: Obliczenia sieci neuronowej (Forward + Backward + AdamW)
            t_comp0 = time.perf_counter()
            q_in = torch.stack([fetched[int(pid)] for pid in b_pos]).to(DEVICE)
            n_in = torch.stack([torch.stack([fetched[nid] for nid in negs]) for negs in b_negs]).to(DEVICE)

            q_vec = model(q_in)
            n_vec = model(n_in.view(-1, n_in.size(-1))).view(BATCH_QUERIES, NEG_PER_QUERY, -1)

            pos_logits = (q_vec * q_vec).sum(dim=-1, keepdim=True) / 0.05
            neg_logits = torch.bmm(n_vec, q_vec.unsqueeze(-1)).squeeze(-1) / 0.05
            loss = F.cross_entropy(torch.cat([pos_logits, neg_logits], dim=-1), torch.zeros(BATCH_QUERIES, dtype=torch.long, device=DEVICE))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_compute_s += time.perf_counter() - t_comp0

            epoch_loss += loss.item()
            steps += 1

        final_loss = epoch_loss / steps

    if bt_wrapper:
        bt_wrapper.close()

    total_time = total_io_s + total_compute_s
    print(f"[{mode:18s}] Total: {total_time:6.2f}s (Data I/O: {total_io_s:6.2f}s | NN Compute: {total_compute_s:5.2f}s) | Final Loss: {final_loss:.4f}")


def main():
    all_ids = np.fromfile(QUERIES_BIN, dtype=np.int64)
    bt = BloomTreePythonWrapper(PARQUET_FILE)
    pool_map = bt.fetch_batch(all_ids[:1024])
    bt.close()

    pool_ids = np.array(list(pool_map.keys()), dtype=np.int64)
    pool_embs = torch.stack([pool_map[int(i)] for i in pool_ids])
    train_ids = pool_ids[:256]

    torch.manual_seed(42)
    base_model = DualEncoder(pool_embs.shape[1])
    base_weights = {k: v.clone() for k, v in base_model.state_dict().items()}

    for mode in ["FullParquetScan", "PyArrowFlatBloom", "BloomTreeBatched"]:
        run_finetuning(mode, base_weights, train_ids, pool_ids, pool_embs)


if __name__ == "__main__":
    main()