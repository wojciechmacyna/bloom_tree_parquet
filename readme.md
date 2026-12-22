# BloomTree in Apache Parquet

**Zero-Migration Hierarchical Pruning: Accelerating Point Lookups, Batched Vector/Feature Hydration, and Streaming ML Pipelines**

BloomTree is a lightweight, in-memory multiway filter hierarchy built over native Apache Parquet per-Row-Group `BlockSplitBloomFilter` bitsets. By materializing the bitwise `OR` of child filters at each internal node ($BF = 16$), BloomTree prunes entire subtrees in $O(1)$ whenever an internal probe returns `false`—without modifying a single byte of existing Parquet files or deploying external key-value stores (e.g., RocksDB, Redis). It cuts point-lookup and negative-existence latency by up to **134.94×** in selection and **690.5×** end-to-end on clustered data.

For continuous ingestion and dynamic ML workloads, BloomTree integrates into a three-tier **Hot–Warm–Cold** architecture coordinated via lock-free **Copy-on-Write / RCU snapshots** (`StreamingBloomSelector`) and **amortized top-down multi-key batch pruning** (`selectCandidatesBatch`), exposed to Python and PyTorch via a zero-overhead `ctypes` C-API bridge (`libstreaming_bloom.so`).

---

## 1. Repository Structure

```text
bloom_tree_parquet/
├── CMakeLists.txt                       # C++20 + Apache Arrow / Parquet 26.x build config
├── include/
│   ├── bloom_tree_types.hpp             # Leaf, Node, and BloomTreeGroup definitions
│   ├── hot_warm_cold_index.hpp          # Static Hot-Warm-Cold index primitives
│   └── streaming_bloom_selector.hpp     # Lock-free RCU streaming engine + selectCandidatesBatch
├── src/
│   ├── generate_data.cpp                # Synthetic 10M-row Parquet dataset generator
│   ├── main.cpp                         # C++ benchmark harness (--selection-only, E2E I/O, Streaming)
│   └── streaming_bloom_c_api.cpp        # extern "C" bridge compiled to libstreaming_bloom.so
├── generate_data.py                     # Python synthetic Parquet / workload generator
├── ms_macro.py                          # Prepares real MS MARCO Parquet datasets (W1–W4)
├── benchmark_baselines_ads.py           # VLDB ADS baseline: BloomTree vs. PyArrow Dataset vs. DuckDB
├── benchmark_rag_hydration.py           # Case Study 1: Batched RAG Vector Hydration
├── benchmark_gnn_sampling.py            # Case Study 2: GNN Subgraph / Neighbor Feature Sampling
├── benchmark_finetune_e2e.py            # Case Study 3: End-to-End Fine-Tuning / Experience Replay
├── train_msmarco_bloom.py               # MS MARCO PyTorch training with BloomTree pruning
├── benchmark_streaming_ml.py            # Streaming ML: Live RAG & Online Continual Learning
└── scripts/
    ├── plot_e2e.py                      # Generates End-to-End selection vs. Arrow I/O plots
    ├── plot_selectivity.py              # Generates 0.01% needle to 5% scan selectivity plots
    └── plot_ml_case_studies.py          # Generates ML case study figures
```

---

#### Option A: Conda Environment (Recommended for ABI Consistency)
When Arrow/Parquet are installed via Conda, use the Conda-provided `gxx_linux-64` toolchain so that C++ headers match the Conda `libstdc++.so.6`. Mixing the system `/usr/bin/g++` with Conda's `libstdc++` can cause ABI mismatches and memory corruption (`SIGSEGV`) at runtime.

```bash
source $(conda info --base)/etc/profile.d/conda.sh
conda activate bloomtree
conda install -y gxx_linux-64 cmake ninja pip
hash -r
unset CMAKE_ROOT

# Python dependencies (use --index-url https://download.pytorch.org/whl/cpu for CPU-only)
pip install numpy pyarrow torch duckdb datasets matplotlib

rm -rf build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++ \
  -DCMAKE_C_COMPILER=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
cmake --build build -j$(nproc)

#### Option B:

```bash
sudo apt update
sudo apt install -y build-essential cmake libarrow-dev libparquet-dev
pip install pyarrow numpy torch duckdb datasets matplotlib
```

### Build Instructions
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

This builds three targets in `build/`:
- `./build/generate_parquet` — generates synthetic Parquet test files with native `BlockSplitBloomFilter`s.
- `./build/parquet_bloom_selector` — benchmarks `Flat` vs. recursive `BloomTree` and the `Hot–Warm–Cold` streaming selector in C++.
- `./build/libstreaming_bloom.so` — shared C-ABI library exposing `StreamingBloomSelector` and `selectCandidatesBatch` to Python/PyTorch via `ctypes`.
- `./build/libstreaming_bloom.so` — shared C-ABI library exposing `StreamingBloomSelector` and `selectCandidatesBatch` to Python/PyTorch via `ctypes`.
- `./build/libbloom_tree.so` — shared C-ABI library exposing the `bt_*` `BloomTree` wrapper used by `benchmark_rag_hydration.py`, `benchmark_gnn_sampling.py`, and `benchmark_finetune_e2e.py`.

---

## 3. Python / PyTorch Integration (`libstreaming_bloom.so`)

`StreamingPyBloomTree` (defined in `benchmark_streaming_ml.py`) wraps `./build/libstreaming_bloom.so` so Python ingestion threads can publish newly closed Row Groups while concurrent PyTorch inference or training threads hydrate embedding tensors without stop-the-world pauses:

```python
import numpy as np
from benchmark_streaming_ml import StreamingPyBloomTree

tree = StreamingPyBloomTree(
    lib_path="./build/libstreaming_bloom.so",
    parquet_path="./w2_msmarco_dispersed_fpp0p0001.parquet",
    id_col="doc_id",
    emb_col="embedding",
    warm_threshold=64,
    bf=16,
)

# Write path: register newly finalized Parquet Row Groups
for rg_idx in range(200):
    tree.on_rg_closed(rg_idx)

# Read path: amortized top-down batch pruning + Arrow Row Group hydration
batch_ids = np.array([1042, 8891, 45012, 99104], dtype=np.int64)
embeddings = tree.fetch_embeddings(batch_ids)  # returns torch.FloatTensor
tree.close()
```

---

## 4. Reproducing the Experiments

### Experiment 1: Static Scaling (`100` to `10,000` Row Groups, `CLUSTERED` vs. `DISPERSED`)
Generates 10M-row datasets across 5 Row Group granularities and 2 physical key layouts (`FPP = 0.005`), then runs in-memory selection and streaming replay benchmarks:

```bash
FILES=()
for RG in 100 500 1000 5000 10000; do
    for LAYOUT in DISPERSED CLUSTERED; do
        F="test_10m_rg${RG}_${LAYOUT}_fpp0p005.parquet"
        ./build/generate_parquet "$F" "$RG" "$LAYOUT" 0.005
        FILES+=("$F")
    done
done

./build/parquet_bloom_selector --selection-only "${FILES[@]}"
```

### Experiment 2: End-to-End Query Execution (`FPP = 0.005` vs. `FPP = 0.0001`)
Evaluates full wall-clock latency (**candidate selection → `ReadRowGroup` → column scan verification**) at 10,000 Row Groups to observe Amdahl's Law and false-positive Arrow I/O overhead:

```bash
./build/generate_parquet test_10m_rg10000_DISPERSED_fpp0p0001.parquet 10000 DISPERSED 0.0001
./build/generate_parquet test_10m_rg10000_CLUSTERED_fpp0p0001.parquet 10000 CLUSTERED 0.0001

./build/parquet_bloom_selector \
  test_10m_rg10000_DISPERSED_fpp0p005.parquet \
  test_10m_rg10000_CLUSTERED_fpp0p005.parquet \
  test_10m_rg10000_DISPERSED_fpp0p0001.parquet \
  test_10m_rg10000_CLUSTERED_fpp0p0001.parquet

python3 scripts/plot_e2e.py
```

### Experiment 3: Needle-in-a-Haystack Selectivity Sweep (`0.01%` to `5.00%`)
Tests key frequencies from a **single Row Group (`1 RG = 0.01%`)** up to **500 Row Groups (`5.00%`)** out of 10,000 Row Groups:

```bash
SEL_FILES=()
for TRG in 1 10 100 500; do
    F1="test_10m_rg10000_trg${TRG}_DISPERSED_fpp0p0001.parquet"
    F2="test_10m_rg10000_trg${TRG}_DISPERSED_fpp0p005.parquet"
    F3="test_10m_rg10000_trg${TRG}_CLUSTERED_fpp0p0001.parquet"
    ./build/generate_parquet "$F1" 10000 DISPERSED 0.0001 "$TRG"
    ./build/generate_parquet "$F2" 10000 DISPERSED 0.005  "$TRG"
    ./build/generate_parquet "$F3" 10000 CLUSTERED 0.0001 "$TRG"
    SEL_FILES+=("$F1" "$F2" "$F3")
done

./build/parquet_bloom_selector --selection-only "${SEL_FILES[@]}"
python3 scripts/plot_selectivity.py
```

### Experiment 4: ML Pipelines — Static Case Studies & Streaming (`MS MARCO`, $d=128$, $\text{FPP}=10^{-4}$)
Prepares the real MS MARCO Parquet datasets (`w1_msmarco_clustered_fpp0p0001.parquet`, `w2_msmarco_dispersed_fpp0p0001.parquet`, `w4_msmarco_dispersed_fpp0p005.parquet`) and runs all ML case studies in PyTorch:

```bash
# 1. Prepare MS MARCO Parquet datasets (if not already generated)

curl -L "https://huggingface.co/datasets/Tevatron/msmarco-passage-corpus/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet" -o msmarco_raw_0.parquet
curl -L "https://huggingface.co/datasets/Tevatron/msmarco-passage-corpus/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet" -o msmarco_raw_1.parquet
curl -L "https://huggingface.co/datasets/Tevatron/msmarco-passage-corpus/resolve/refs%2Fconvert%2Fparquet/default/train/0002.parquet" -o msmarco_raw_2.parquet


python3 ms_macro.py

# 2. Static ML Case Studies (RAG Hydration, GNN Sampling, E2E Fine-Tuning)
python3 benchmark_rag_hydration.py
python3 benchmark_gnn_sampling.py
python3 benchmark_finetune_e2e.py
python3 train_msmarco_bloom.py
python3 scripts/plot_ml_case_studies.py

# 3. Streaming ML Pipelines (Live RAG + Online Continual Learning over Hot-Warm-Cold RCU)
python3 benchmark_streaming_ml.py
```

### Experiment 5: Production Parquet Engine Baselines (`PyArrow Dataset` & `DuckDB`)
Compares `StreamingBloomTreeBatched` against `PyArrow Dataset` pushdown and 4-thread `DuckDB` on MS MARCO Workload W2 (`3,963,538` rows, `3,964` Row Groups, $B=16 \times k=8 = 128$ keys/batch):

```bash
python3 benchmark_baselines_ads.py --parquet ./w2_msmarco_dispersed_fpp0p0001.parquet --neg-ratio 0.0
python3 benchmark_baselines_ads.py --parquet ./w2_msmarco_dispersed_fpp0p0001.parquet --neg-ratio 0.8
python3 benchmark_baselines_ads.py --parquet ./w2_msmarco_dispersed_fpp0p0001.parquet --neg-ratio 1.0
```

Optional flags: `--batches <N>` (default `100`), `--batch-keys <M>` (default `128`), `--warm-threshold <T>` (default `64`), `--threads <K>` (default `4`), `--s3-rtt-ms <MS>` (simulated object-storage GET RTT per Row Group, default `0.0`).

---

## 5. Summary of Key Findings (`BF = 16`)

### Synthetic Analytical Workloads (`10,000` Row Groups)

| Workload / Selectivity | Layout | Leaf FPP | Flat Sel (µs) | Tree Sel (µs) | Sel Speedup | Flat E2E (µs) | Tree E2E (µs) | E2E Speedup |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `ABSENT` (`0.00%`) | `CLUSTERED` | `0.0001` | 235.56 | **1.75** | **134.94×** | 317.64 | **0.46** | **690.5×** |
| `ABSENT` (`0.00%`) | `DISPERSED` | `0.0001` | 328.00 | **131.50** | **2.49×** | 350.72 | **201.53** | **1.74×** |
| Needle (`1 RG` / `0.01%`) | `CLUSTERED` | `0.0001` | 333.01 | **137.55** | **2.42×** | 455.81 | **331.67** | **1.37×** |
| Needle (`1 RG` / `0.01%`) | `DISPERSED` | `0.0001` | 335.30 | **166.91** | **2.01×** | 449.07 | **344.89** | **1.30×** |
| Narrow (`10 RGs` / `0.10%`) | `CLUSTERED` | `0.0001` | 338.23 | **12.43** | **27.22×** | 1,460.98 | **929.06** | **1.57×** |
| Broad (`500 RGs` / `5.00%`) | `CLUSTERED` | `0.0001` | 242.12 | **31.98** | **7.57×** | 40,007.70 | **39,299.60** | 1.02× |

### Production Engine Baselines (`MS MARCO` W2, `3,964` RGs, $B=16 \times k=8 = 128$ keys/batch, 100 batches)

| Negative Ratio | Engine | Build (ms) | Avg RGs | $p_{50}$ (ms) | $p_{95}$ (ms) | $p_{99}$ (ms) | Throughput (QPS) | Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0%** (All Hits) | PyArrow Dataset | 12.46 | 3,964.0 | 1,346.23 | 1,451.94 | 1,506.51 | 11.8 | 100.00% |
| | DuckDB (4 threads) | 153.08 | 3,964.0 | **173.42** | **202.01** | **256.09** | **91.3** | 100.00% |
| | **BloomTree (Ours)** | 141.14 | **141.4** | 201.08 | 307.41 | 315.52 | 75.9 | 100.00% |
| **80%** (Sparse) | PyArrow Dataset | 13.26 | 3,964.0 | 1,419.77 | 1,895.74 | 2,027.60 | 11.0 | 100.00% |
| | DuckDB (4 threads) | 143.01 | 3,964.0 | 115.03 | 161.26 | 173.03 | 132.6 | 100.00% |
| | **BloomTree (Ours)** | 125.47 | **41.4** | **63.22** | **76.78** | **117.94** | **248.0** | 100.00% |
| **100%** (Negative) | PyArrow Dataset | 11.02 | 3,964.0 | 2,016.00 | 2,537.80 | 2,929.99 | 8.2 | 100.00% |
| | DuckDB (4 threads) | 83.55 | 3,964.0 | 117.70 | 143.50 | 158.71 | 132.5 | 100.00% |
| | **BloomTree (Ours)** | 102.16 | **16.0** | **26.46** | **38.56** | **41.75** | **591.2** | 100.00% |

### Streaming ML Pipelines (`MS MARCO` Workload W2, $d=128$, $\text{FPP}=10^{-4}$, $\tau_{\text{warm}}=64$)

| Streaming ML Workload | Recall | $p_{50}$ / $p_{99}$ Latency | Throughput / Time | Speedup vs. Full Scan |
| :--- | :---: | :---: | :---: | :---: |
| Live RAG (Concurrent Ingestion + Serving, $B=16, k=8$) | **100.0%** | **162.65** / **280.40 ms** | **91.9 QPS** | **8.43×** |
| Online Continual Learning (300 Replay Steps, $M=128$) | **100.0%** | **138.76** / **267.53 ms** | **44.23 s** (vs. 114.87 s) | **2.60×** |

### Sizing & Engineering Guidelines
1. **Use `BF = 16` with native recursion:** At 10,000 Row Groups, $BF = 16$ caps tree height at 4 levels with a **1.44×** memory footprint (`58.86 MB` vs. `40.96 MB` native) and `95.39 ms` build time.
2. **Prevent internal `OR` saturation & batch blow-up:** On dispersed data, internal node false-positive probability scales as $P_{\text{FP}}(\text{node}) = 1 - (1 - \text{FPP})^k$. For batched ML queries of size $M$, provision leaf filters via $M \cdot \text{FPP}_{\text{leaf}} \le 0.05$ (e.g., $\text{FPP} \le 10^{-4}$ for $M \le 128$).
3. **Stream with `Hot–Warm–Cold` + RCU Snapshots:** Scanning a small `Warm` buffer (`< 64` RGs) linearly while rebuilding `Cold` trees asynchronously eliminates stop-the-world stalls (`p99 < 0.38 ms` in C++ selection) and sustains **100.0% recall** during concurrent ML ingestion.