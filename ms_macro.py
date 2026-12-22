import glob
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TARGET_ROWS = 10_000_000
ROWS_PER_RG = 1_000
EMBED_DIM = 128

def prepare_real_datasets():
    files = sorted(glob.glob("msmarco_raw*.parquet"))
    if not files:
        raise FileNotFoundError("Missing msmarco_raw*.parquet files - download them via curl first.")

    print(f"1. Loading docid from {len(files)} Parquet file(s)...")
    tables = [pq.read_table(f, columns=["docid"]) for f in files]
    raw_table = pa.concat_tables(tables)

    n_rows = min(len(raw_table), TARGET_ROWS)
    doc_ids = raw_table["docid"].cast(pa.int64()).to_numpy()[:n_rows]
    print(f"Loaded {n_rows:,} MS MARCO records.")

    rng = np.random.default_rng(42)
    embeddings = rng.standard_normal((n_rows, EMBED_DIM), dtype=np.float32)

    table_dispersed = pa.table({
        "doc_id": pa.array(doc_ids, type=pa.int64()),
        "embedding": pa.FixedSizeListArray.from_arrays(
            pa.array(embeddings.ravel(), type=pa.float32()), EMBED_DIM
        )
    })

    sort_idx = np.argsort(doc_ids)
    table_clustered = table_dispersed.take(pa.array(sort_idx))

    bloom_1e4 = {"doc_id": {"ndv": ROWS_PER_RG, "fpp": 0.0001}}
    bloom_5e3 = {"doc_id": {"ndv": ROWS_PER_RG, "fpp": 0.005}}

    print("2. Writing W1: Clustered (FPP = 0.0001)...")
    pq.write_table(
        table_clustered,
        "w1_msmarco_clustered_fpp0p0001.parquet",
        row_group_size=ROWS_PER_RG,
        compression="zstd",
        bloom_filter_options=bloom_1e4,
        write_statistics=False
    )

    print("3. Writing W2: Dispersed (FPP = 0.0001)...")
    pq.write_table(
        table_dispersed,
        "w2_msmarco_dispersed_fpp0p0001.parquet",
        row_group_size=ROWS_PER_RG,
        compression="zstd",
        bloom_filter_options=bloom_1e4,
        write_statistics=False
    )

    print("4. Writing W4: Dispersed High-FPP Stress Test (FPP = 0.005)...")
    pq.write_table(
        table_dispersed,
        "w4_msmarco_dispersed_fpp0p005.parquet",
        row_group_size=ROWS_PER_RG,
        compression="zstd",
        bloom_filter_options=bloom_5e3,
        write_statistics=False
    )

    print("5. Generating Zipfian batch queries...")
    zipf_ranks = rng.zipf(1.15, size=50_000) % n_rows
    sampled_ids = doc_ids[zipf_ranks].astype(np.int64)
    sampled_ids.tofile("queries_present.bin")

    absent_ids = np.arange(n_rows + 1_000_000, n_rows + 1_050_000, dtype=np.int64)
    absent_ids.tofile("queries_absent.bin")
    print("Done! Parquet files and binary query vectors saved.")

if __name__ == "__main__":
    prepare_real_datasets()
