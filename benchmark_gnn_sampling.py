import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_finetune_e2e import BloomTreePythonWrapper

PARQUET_FILE = "w2_msmarco_dispersed_fpp0p0001.parquet"
QUERIES_BIN = "queries_present.bin"
SEED_BATCH_SIZE = 16   # Liczba wierzchołków docelowych (seed nodes) w mini-batchu
FANOUT_L1 = 4          # Liczba losowanych sąsiadów 1-hop
FANOUT_L2 = 2          # Liczba losowanych sąsiadów 2-hop (max 16*(1+4+8) = 208 -> po deduplikacji M ~ 130)
NUM_STEPS = 25         # Liczba kroków treningowych GNN
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Prosta warstwa agregująca GraphSAGE (mean aggregation)
class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, h_self: torch.Tensor, h_neigh_mean: torch.Tensor) -> torch.Tensor:
        return F.relu(self.lin_self(h_self) + self.lin_neigh(h_neigh_mean))


# Budowa syntetycznej listy sąsiedztwa (CSR) na puli prawdziwych ID z pliku Parquet
def build_sparse_graph(node_ids: np.ndarray, avg_degree: int = 12, seed: int = 42) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(node_ids)
    adj = {}
    for i, nid in enumerate(node_ids):
        neigh_idx = rng.choice(n, size=avg_degree, replace=False)
        adj[int(nid)] = node_ids[neigh_idx]
    return adj


# 2-warstwowy sampler sąsiedztwa (GraphSAGE 2-hop)
def sample_2hop_neighborhood(
    seeds: np.ndarray,
    adj: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[int, np.ndarray]]:
    l1_map = {}
    l1_all = []
    for s in seeds:
        nbrs = rng.choice(adj[int(s)], size=FANOUT_L1, replace=False)
        l1_map[int(s)] = nbrs
        l1_all.append(nbrs)
    l1_unique = np.unique(np.concatenate(l1_all))

    l2_map = {}
    l2_all = []
    for u in l1_unique:
        nbrs = rng.choice(adj[int(u)], size=FANOUT_L2, replace=False)
        l2_map[int(u)] = nbrs
        l2_all.append(nbrs)
    l2_unique = np.unique(np.concatenate(l2_all))

    # Wszystkie unikalne wierzchołki potrzebne do wykonania 2-warstwowego forward pass
    required_nodes = np.unique(np.concatenate([seeds, l1_unique, l2_unique]))
    return required_nodes, l1_map, l2_map


def run_gnn_benchmark(mode: str, batches: list, emb_dim: int):
    dataset = ds.dataset(PARQUET_FILE, format="parquet")
    bt_wrapper = BloomTreePythonWrapper(PARQUET_FILE) if mode == "BloomTreeBatched" else None

    torch.manual_seed(42)
    sage1 = GraphSAGELayer(emb_dim, 256).to(DEVICE)
    sage2 = GraphSAGELayer(256, 64).to(DEVICE)
    head = nn.Linear(64, 2).to(DEVICE)
    optimizer = torch.optim.Adam(list(sage1.parameters()) + list(sage2.parameters()) + list(head.parameters()), lr=1e-3)

    io_time_s = 0.0
    gnn_time_s = 0.0
    batch_sizes = []

    for seeds, required_nodes, l1_map, l2_map in batches:
        batch_sizes.append(len(required_nodes))

        # 1. Pobieranie cech wierzchołków (Node Feature Hydration z Parquet)
        t_io0 = time.perf_counter()
        if mode == "FullParquetScan":
            tbl = dataset.to_table(columns=["doc_id", "embedding"])
            tbl = tbl.filter(pc.is_in(tbl["doc_id"], value_set=pa.array(required_nodes)))
            feat_map = {int(k): v for k, v in zip(tbl["doc_id"].to_numpy(), torch.tensor(tbl["embedding"].to_pylist(), dtype=torch.float32))}
        elif mode == "PyArrowFlatBloom":
            tbl = dataset.to_table(
                columns=["doc_id", "embedding"],
                filter=pc.field("doc_id").isin(required_nodes.tolist()),
            )
            feat_map = {int(k): v for k, v in zip(tbl["doc_id"].to_numpy(), torch.tensor(tbl["embedding"].to_pylist(), dtype=torch.float32))}
        else:  # BloomTreeBatched
            feat_map = bt_wrapper.fetch_batch(required_nodes)
        io_time_s += time.perf_counter() - t_io0

        # 2. Propagacja GNN 2-hop (agregacja sąsiedztwa + krok optymalizatora)
        t_gnn0 = time.perf_counter()
        # Warstwa 1 dla wszystkich wierzchołków 1-hop (agregując 2-hop)
        l1_nodes = list(l2_map.keys())
        h1_map = {}
        for u in l1_nodes:
            h_u = feat_map[u].to(DEVICE)
            h_n2 = torch.stack([feat_map[int(v)] for v in l2_map[u]]).to(DEVICE).mean(dim=0)
            h1_map[u] = sage1(h_u.unsqueeze(0), h_n2.unsqueeze(0)).squeeze(0)

        # Warstwa 2 dla wierzchołków docelowych (seeds)
        h2_list = []
        for s in seeds:
            h_s = feat_map[int(s)].to(DEVICE)
            # Rzutujemy s do przestrzeni 256-D dla spójności wymiarów z h1_map
            h_s_proj = sage1(h_s.unsqueeze(0), h_s.unsqueeze(0)).squeeze(0)
            h_n1 = torch.stack([h1_map[int(u)] for u in l1_map[int(s)]]).mean(dim=0)
            h2_list.append(sage2(h_s_proj.unsqueeze(0), h_n1.unsqueeze(0)).squeeze(0))

        logits = head(torch.stack(h2_list))
        labels = torch.tensor((seeds % 2).astype(np.int64), device=DEVICE)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        gnn_time_s += time.perf_counter() - t_gnn0

    if bt_wrapper:
        bt_wrapper.close()

    total_s = io_time_s + gnn_time_s
    avg_m = np.mean(batch_sizes)
    print(
        f"[{mode:18s}] Avg M: {avg_m:5.1f} nodes | Total: {total_s:6.2f}s "
        f"(Feature I/O: {io_time_s:6.2f}s | GNN Compute: {gnn_time_s:5.2f}s)"
    )


def main():
    all_ids = np.fromfile(QUERIES_BIN, dtype=np.int64)
    bt = BloomTreePythonWrapper(PARQUET_FILE)
    sample_map = bt.fetch_batch(all_ids[:4096])
    bt.close()

    valid_nodes = np.array(list(sample_map.keys()), dtype=np.int64)
    emb_dim = next(iter(sample_map.values())).shape[0]
    adj = build_sparse_graph(valid_nodes, avg_degree=12)

    rng = np.random.default_rng(123)
    batches = []
    for _ in range(NUM_STEPS):
        seeds = rng.choice(valid_nodes, size=SEED_BATCH_SIZE, replace=False)
        req_nodes, l1_map, l2_map = sample_2hop_neighborhood(seeds, adj, rng)
        batches.append((seeds, req_nodes, l1_map, l2_map))

    for mode in ["FullParquetScan", "PyArrowFlatBloom", "BloomTreeBatched"]:
        run_gnn_benchmark(mode, batches, emb_dim)


if __name__ == "__main__":
    main()