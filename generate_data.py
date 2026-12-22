import pyarrow as pa
import pyarrow.parquet as pq

OUT_FILE = "test_10m_rg10000_fpp0p005.parquet"
NUM_RG = 10_000
ROWS_PER_RG = 1_000          # 10 mln rekordów łącznie
SELECTIVITY_PCT = 5          # 5% = 500 RG na każdy username (PRESENT_5)
TARGET_RGS_PER_USER = NUM_RG * SELECTIVITY_PCT // 100
STRIDE = NUM_RG // TARGET_RGS_PER_USER  # 20 -> równomierne rozproszenie (DISPERSED)
TOTAL_UNIQUE_USERS = (NUM_RG * ROWS_PER_RG) // TARGET_RGS_PER_USER  # 20 000

users = [f"user_{u:06d}" for u in range(TOTAL_UNIQUE_USERS)]

schema = pa.schema([
    pa.field("id", pa.int64()),
    pa.field("username", pa.string()),
])

with pq.ParquetWriter(
    OUT_FILE,
    schema,
    use_dictionary=False,
    bloom_filter_columns=["username"],
    bloom_filter_fpp=0.005,
) as writer:
    row_id = 0
    for rg in range(NUM_RG):
        bucket = rg % STRIDE
        rg_users = users[bucket::STRIDE]  # dokładnie 1000 unikalnych wartości na RG
        batch = pa.RecordBatch.from_arrays(
            [
                pa.array(range(row_id, row_id + ROWS_PER_RG), type=pa.int64()),
                pa.array(rg_users, type=pa.string()),
            ],
            schema=schema,
        )
        writer.write_batch(batch)
        row_id += ROWS_PER_RG

print(f"Wygenerowano {OUT_FILE} ({NUM_RG} RG, {row_id} wierszy)")