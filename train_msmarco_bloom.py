import time
import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

# 1. Konfiguracja
PARQUET_FILE = "w1_msmarco_clustered_fpp0p0001.parquet"
QUERIES_BIN = "queries_present.bin"
BATCH_SIZE = 128
EPOCHS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 2. Strumieniowy Dataset ładujący mini-batche z Parquet przez filtry Blooma
class ParquetBloomBatchDataset(IterableDataset):
    def __init__(self, parquet_path: str, query_ids: np.ndarray, batch_size: int):
        self.dataset = ds.dataset(parquet_path, format="parquet")
        self.query_ids = query_ids
        self.batch_size = batch_size

    def __iter__(self):
        # Tasowanie zapytań w każdej epoce (typowe dla treningu ML)
        rng = np.random.default_rng()
        shuffled_ids = rng.permutation(self.query_ids)

        for start in range(0, len(shuffled_ids), self.batch_size):
            batch_ids = shuffled_ids[start : start + self.batch_size]
            if len(batch_ids) < self.batch_size:
                continue

            # PyArrow używa filtrów Blooma na poziomie Row Groups do przycięcia I/O
            filter_expr = pc.field("doc_id").isin(batch_ids.tolist())
            table = self.dataset.to_table(
                columns=["doc_id", "embedding"],
                filter=filter_expr,
            )

            # Konwersja kolumny embeddingów (ListArray / FixedSizeListArray) na tensor
            emb_list = table["embedding"].to_pylist()
            if not emb_list:
                continue

            x = torch.tensor(emb_list, dtype=torch.float32)
            # Przykładowa etykieta binarna (np. parzystość doc_id) do demonstracji treningu
            doc_ids = table["doc_id"].to_numpy()
            y = torch.tensor((doc_ids % 2).astype(np.float32)).unsqueeze(1)

            yield x, y


# 3. Prosta sieć neuronowa (MLP klasyfikujący / projekcyjny na embeddingach)
class EmbeddingClassifier(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main():
    # Wczytanie identyfikatorów treningowych z pliku binarnego INT64
    query_ids = np.fromfile(QUERIES_BIN, dtype=np.int64)
    print(f"Załadowano {len(query_ids)} zapytań z {QUERIES_BIN} | Urządzenie: {DEVICE}")

    dataset = ParquetBloomBatchDataset(PARQUET_FILE, query_ids, BATCH_SIZE)
    # batch_size=None, ponieważ Dataset sam zwraca gotowe mini-batche
    loader = DataLoader(dataset, batch_size=None)

    # Pobranie pierwszego batcha w celu wykrycia wymiaru embeddingu
    sample_x, _ = next(iter(loader))
    emb_dim = sample_x.shape[1]
    print(f"Wykryty wymiar embeddingu: {emb_dim}")

    model = EmbeddingClassifier(emb_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    # 4. Pętla treningowa
    model.train()
    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        total_loss = 0.0
        steps = 0
        samples = 0

        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            steps += 1
            samples += x.size(0)

        elapsed = time.perf_counter() - t0
        avg_loss = total_loss / max(steps, 1)
        throughput = samples / elapsed
        print(
            f"Epoka {epoch}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Próbki: {samples} | "
            f"Czas: {elapsed:.2f}s ({throughput:.0f} samples/s)"
        )


if __name__ == "__main__":
    main()