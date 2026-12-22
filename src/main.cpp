#include "bloom_tree_types.hpp"
#include "hot_warm_cold_index.hpp"
#include "streaming_bloom_selector.hpp"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/bloom_filter.h>
#include <parquet/bloom_filter_reader.h>
#include <parquet/file_reader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;

// ============================================================
// CONFIGURATION
// ============================================================

/// Number of lookup queries generated per selectivity category in selection benchmarks.
static constexpr size_t QUERIES_PER_CATEGORY = 1000;

/// Unmeasured warmup iterations and measured benchmark rounds for candidate selection.
static constexpr int WARMUP_ROUNDS = 5;
static constexpr int BENCHMARK_ROUNDS = 50;

/// Query count and round parameters for end-to-end (pruning + Parquet decode) benchmarks.
static constexpr size_t E2E_QUERIES_PER_CATEGORY = 100;
static constexpr int E2E_WARMUP_ROUNDS = 1;
static constexpr int E2E_BENCHMARK_ROUNDS = 5;

/// Number of negative probes per filter for empirical false-positive probability (FPP) testing.
static constexpr size_t FPP_QUERIES = 10000;
static constexpr uint64_t RANDOM_SEED = 12345;

/// Tree fanout (B) configurations evaluated across static BloomTree experiments.
static const std::vector<int> BRANCHING_FACTORS = {
    4, 8, 16, 32
};

// ============================================================
// CSV OUTPUT
// ============================================================

static std::ofstream gSelectionCsv;
static std::ofstream gE2ECsv;
static std::ofstream gLevelCsv;
static std::ofstream gFppCsv;
static std::ofstream gStreamingCsv;

static std::string gCurrentFile;
static int gCurrentRowGroups = 0;

/// Wraps a string in double quotes and escapes embedded quotes per RFC 4180.
static std::string csvEscape(const std::string& value) {
    std::string result = "\"";

    for (char c : value) {
        if (c == '"') {
            result += "\"\"";
        } else {
            result += c;
        }
    }

    result += "\"";
    return result;
}

/// Writes the CSV header for Row Group candidate selection latency, check counts, and memory footprint.
static void writeSelectionCsvHeader() {
    gSelectionCsv
        << "file,row_groups,branching_factor,category,variant,queries,"
        << "median_us,q1_us,q3_us,"
        << "flat_findhash_us,internal_findhash_us,"
        << "leaf_findhash_us,sort_us,"
        << "internal_checks,leaf_checks,candidate_visits,"
        << "internal_positive,leaf_positive,"
        << "internal_bytes_checked,leaf_bytes_checked,"
        << "traversal_us,"
        << "tree_build_us,tree_nodes,tree_filter_bytes,"
        << "native_filter_bytes,memory_ratio,correctness\n";
}

/// Writes the CSV header for end-to-end query latency (pruning + Parquet Row Group decoding).
static void writeE2ECsvHeader() {
    gE2ECsv
        << "file,row_groups,branching_factor,category,variant,queries,"
        << "total_median_us,selection_median_us,read_median_us,"
        << "verification_median_us,candidate_rg_visits,"
        << "actual_matches,e2e_speedup,selection_speedup,"
        << "correctness\n";
}

/// Writes the CSV header for per-depth tree traversal instrumentation.
static void writeLevelCsvHeader() {
    gLevelCsv
        << "file,row_groups,branching_factor,category,variant,"
        << "queries,level,visited,positive,children_scheduled,"
        << "findhash_us,traversal_us\n";
}

/// Writes the CSV header for per-Row-Group and aggregate empirical FPP measurements.
static void writeFppCsvHeader() {
    gFppCsv
        << "file,row_groups,filters,queries_per_filter,"
        << "scope,row_group,positive,total_tests,fpp,"
        << "mean_rg_fpp,stddev_rg_fpp\n";
}

/// Writes the CSV header for Hot-Warm-Cold streaming ingestion and lookup latency.
static void writeStreamingCsvHeader() {
    gStreamingCsv
        << "file,row_groups,branching_factor,warm_threshold,"
        << "category,queries,median_us,p95_us,p99_us,"
        << "rebuilds_triggered,correctness\n";
}

// ============================================================
// UTILITY
// ============================================================

/// Computes elapsed wall-clock time in microseconds between two steady_clock timestamps.
static double elapsedUs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

/// Computes elapsed wall-clock time in nanoseconds between two steady_clock timestamps.
static double elapsedNs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::nano>(end - start).count();
}

/// Computes the exact median of a numeric sample vector.
static double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());
    const size_t n = values.size();

    if (n % 2 == 0) {
        return (values[n / 2 - 1] + values[n / 2]) / 2.0;
    }

    return values[n / 2];
}

/// Computes a linearly interpolated percentile p in [0.0, 1.0] from a numeric sample vector.
static double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());
    const double position = p * static_cast<double>(values.size() - 1);
    const size_t lower = static_cast<size_t>(position);
    const size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = position - lower;

    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

/// Logs an error message to standard error.
static void printError(const std::string& message) {
    std::cerr << "ERROR: " << message << std::endl;
}

// ============================================================
// INITIALIZE MATERIALIZED BLOOM FILTER
// ============================================================

/// Instantiates a native Parquet BlockSplitBloomFilter from raw bitset bytes.
static std::unique_ptr<parquet::BlockSplitBloomFilter>
createFilter(const std::vector<uint8_t>& bits) {
    auto filter = std::make_unique<parquet::BlockSplitBloomFilter>();
    filter->Init(bits.data(), static_cast<uint32_t>(bits.size()));
    return filter;
}

// ============================================================
// BUILD MULTIWAY OR TREE (STATIC BENCHMARK)
// ============================================================

/// Recursively constructs a balanced B-ary BloomTree node over leaves[indexes[begin..end)],
/// merging child bitsets via bitwise OR at internal nodes.
static std::unique_ptr<Node> buildNode(
    const std::vector<Leaf>& leaves,
    const std::vector<int>& indexes,
    size_t begin,
    size_t end,
    int branchingFactor) {
    if (begin >= end) {
        return nullptr;
    }

    auto node = std::make_unique<Node>();

    if (end - begin == 1) {
        const int index = indexes[begin];
        node->leafIndex = index;
        node->filter = createFilter(leaves[index].bits);
        return node;
    }

    const size_t count = end - begin;
    const size_t childCount = std::min(static_cast<size_t>(branchingFactor), count);
    const size_t baseSize = count / childCount;
    const size_t remainder = count % childCount;

    size_t position = begin;

    for (size_t i = 0; i < childCount; ++i) {
        const size_t currentSize = baseSize + (i < remainder ? 1 : 0);
        const size_t childEnd = position + currentSize;

        node->children.push_back(
            buildNode(leaves, indexes, position, childEnd, branchingFactor));

        position = childEnd;
    }

    const uint32_t bitsetSize = leaves[indexes[begin]].bitsetSize;
    std::vector<uint8_t> aggregate(bitsetSize, 0);

    for (size_t i = begin; i < end; ++i) {
        const auto& bits = leaves[indexes[i]].bits;
        for (uint32_t b = 0; b < bitsetSize; ++b) {
            aggregate[b] |= bits[b];
        }
    }

    node->filter = createFilter(aggregate);
    return node;
}

/// Partitions leaves by bitset byte size and builds one BloomTreeGroup per distinct size.
static std::vector<BloomTreeGroup> buildTrees(
    const std::vector<Leaf>& leaves,
    int branchingFactor) {
    std::map<uint32_t, std::vector<int>> groups;

    for (size_t i = 0; i < leaves.size(); ++i) {
        groups[leaves[i].bitsetSize].push_back(static_cast<int>(i));
    }

    std::vector<BloomTreeGroup> trees;

    for (const auto& [size, indexes] : groups) {
        BloomTreeGroup group;
        group.bitsetSize = size;
        group.root = buildNode(leaves, indexes, 0, indexes.size(), branchingFactor);
        trees.push_back(std::move(group));
    }

    return trees;
}

// ============================================================
// TREE MEMORY AND NODE COUNT
// ============================================================

/// Recursively sums the Bloom filter bitset byte size across all nodes in a subtree.
static uint64_t countTreeMemory(const Node* node) {
    if (!node) {
        return 0;
    }

    uint64_t result = 0;
    if (node->filter) {
        result += node->filter->GetBitsetSize();
    }

    for (const auto& child : node->children) {
        result += countTreeMemory(child.get());
    }

    return result;
}

/// Recursively counts the total number of internal and leaf nodes in a subtree.
static uint64_t countTreeNodes(const Node* node) {
    if (!node) {
        return 0;
    }

    uint64_t result = 1;
    for (const auto& child : node->children) {
        result += countTreeNodes(child.get());
    }

    return result;
}

/// Builds the static B-ary BloomTree forest and records build latency, node count,
/// and total filter memory footprint.
static TreeStatistics buildTreeWithStatistics(
    const std::vector<Leaf>& leaves,
    int branchingFactor,
    std::vector<BloomTreeGroup>& trees) {
    TreeStatistics stats;

    const auto start = Clock::now();
    trees = buildTrees(leaves, branchingFactor);
    const auto end = Clock::now();

    stats.buildTimeUs = elapsedUs(start, end);

    for (const auto& tree : trees) {
        stats.memoryBytes += countTreeMemory(tree.root.get());
        stats.nodes += countTreeNodes(tree.root.get());
    }

    return stats;
}

// ============================================================
// HASH
// ============================================================

/// Computes the 64-bit Parquet BlockSplitBloomFilter hash for a string key.
static uint64_t queryHash(
    const std::vector<Leaf>& leaves,
    const std::string& value) {
    return leaves.front().nativeFilter->Hash(value);
}

// ============================================================
// EMPIRICAL FALSE POSITIVE RATE
// ============================================================

/// Evaluates empirical false-positive probability (FPP) across all Row Group Bloom filters
/// using synthetic absent keys and writes per-RG and global statistics to gFppCsv.
static bool measureEmpiricalFpp(
    const std::vector<Leaf>& leaves,
    const std::unordered_map<std::string, std::vector<int>>& membership,
    size_t queryCount) {
    if (leaves.empty() || queryCount == 0) {
        printError("Cannot measure FPP: empty filters or query set");
        return false;
    }

    std::cout << "\n========== EMPIRICAL FPP MEASUREMENT ==========" << std::endl;
    std::cout << "Filters: " << leaves.size() << std::endl;
    std::cout << "Absent queries per filter: " << queryCount << std::endl;

    std::vector<std::string> absentQueries;
    absentQueries.reserve(queryCount);

    uint64_t candidateId = 0;
    while (absentQueries.size() < queryCount) {
        std::string value =
            "__FPP_ABSENT_QUERY_" + std::to_string(candidateId++) + "__";

        if (membership.find(value) != membership.end()) {
            continue;
        }
        absentQueries.push_back(std::move(value));
    }

    std::vector<uint64_t> positivesPerFilter(leaves.size(), 0);
    const auto start = Clock::now();

    for (const auto& value : absentQueries) {
        const uint64_t hash = queryHash(leaves, value);
        for (size_t i = 0; i < leaves.size(); ++i) {
            if (leaves[i].nativeFilter->FindHash(hash)) {
                ++positivesPerFilter[i];
            }
        }
    }

    const auto end = Clock::now();
    const double measurementUs = elapsedUs(start, end);

    uint64_t totalPositives = 0;
    std::vector<double> fppValues;
    fppValues.reserve(leaves.size());

    for (size_t i = 0; i < leaves.size(); ++i) {
        totalPositives += positivesPerFilter[i];
        const double fpp =
            static_cast<double>(positivesPerFilter[i]) /
            static_cast<double>(queryCount);
        fppValues.push_back(fpp);
    }

    const double meanFpp =
        std::accumulate(fppValues.begin(), fppValues.end(), 0.0) /
        static_cast<double>(fppValues.size());

    double variance = 0.0;
    for (double value : fppValues) {
        const double diff = value - meanFpp;
        variance += diff * diff;
    }
    variance /= static_cast<double>(fppValues.size());
    const double stddevFpp = std::sqrt(variance);

    const uint64_t totalTests =
        static_cast<uint64_t>(leaves.size()) *
        static_cast<uint64_t>(queryCount);

    const double globalFpp =
        totalTests > 0
            ? static_cast<double>(totalPositives) / static_cast<double>(totalTests)
            : 0.0;

    std::cout << "Global empirical FPP: " << std::fixed << std::setprecision(8)
              << globalFpp << " (time: " << std::setprecision(2)
              << measurementUs << " us)" << std::endl;

    for (size_t i = 0; i < leaves.size(); ++i) {
        const double fpp =
            static_cast<double>(positivesPerFilter[i]) /
            static_cast<double>(queryCount);

        if (gFppCsv.is_open()) {
            gFppCsv
                << csvEscape(gCurrentFile) << ','
                << gCurrentRowGroups << ','
                << leaves.size() << ','
                << queryCount << ','
                << "ROW_GROUP" << ','
                << leaves[i].rowGroup << ','
                << positivesPerFilter[i] << ','
                << queryCount << ','
                << fpp << ",,"
                << '\n';
        }
    }

    if (gFppCsv.is_open()) {
        gFppCsv
            << csvEscape(gCurrentFile) << ','
            << gCurrentRowGroups << ','
            << leaves.size() << ','
            << queryCount << ','
            << "GLOBAL" << ','
            << -1 << ','
            << totalPositives << ','
            << totalTests << ','
            << globalFpp << ','
            << meanFpp << ','
            << stddevFpp
            << '\n';
        gFppCsv.flush();
    }

    return true;
}

// ============================================================
// FLAT BLOOM SELECTION
// ============================================================

/// Baseline flat selection: linearly probes every Row Group's native Bloom filter,
/// appends unindexed Row Groups, and returns sorted candidate Row Group IDs.
static std::vector<int> flatSelect(
    const std::vector<Leaf>& leaves,
    const std::vector<int>& missingRowGroups,
    uint64_t hash,
    Measurement* measurement = nullptr) {
    std::vector<int> candidates;
    candidates.reserve(leaves.size() + missingRowGroups.size());

    for (const auto& leaf : leaves) {
        if (measurement) {
            ++measurement->leafChecks;
            const auto start = Clock::now();
            const bool found = leaf.nativeFilter->FindHash(hash);
            const auto end = Clock::now();

            measurement->leafFindHashNs += elapsedNs(start, end);
            measurement->leafBytesChecked += leaf.nativeFilter->GetBitsetSize();
            if (found) {
                ++measurement->leafPositive;
                candidates.push_back(leaf.rowGroup);
            }
        } else {
            if (leaf.nativeFilter->FindHash(hash)) {
                candidates.push_back(leaf.rowGroup);
            }
        }
    }

    candidates.insert(candidates.end(),
                      missingRowGroups.begin(),
                      missingRowGroups.end());

    if (measurement) {
        const auto start = Clock::now();
        std::sort(candidates.begin(), candidates.end());
        const auto end = Clock::now();
        measurement->sortNs += elapsedNs(start, end);
    } else {
        std::sort(candidates.begin(), candidates.end());
    }

    return candidates;
}

// ============================================================
// RECURSIVE TREE SEARCH
// ============================================================

/// Recursively traverses a BloomTree node, pruning subtrees on negative hash probes
/// and optionally recording per-node-type check counts and FindHash latency.
static void searchRecursive(
    const Node* node,
    uint64_t hash,
    const std::vector<Leaf>& leaves,
    std::vector<int>& candidates,
    Measurement* measurement) {
    if (!node) {
        return;
    }

    if (measurement) {
        if (node->isLeaf()) {
            ++measurement->leafChecks;
        } else {
            ++measurement->internalChecks;
        }
    }

    bool found;

    if (measurement) {
        const auto start = Clock::now();
        found = node->filter->FindHash(hash);
        const auto end = Clock::now();

        const double durationNs = elapsedNs(start, end);
        const uint64_t bytes = node->filter->GetBitsetSize();

        if (node->isLeaf()) {
            measurement->leafFindHashNs += durationNs;
            measurement->leafBytesChecked += bytes;
            if (found) {
                ++measurement->leafPositive;
            }
        } else {
            measurement->internalFindHashNs += durationNs;
            measurement->internalBytesChecked += bytes;
            if (found) {
                ++measurement->internalPositive;
            }
        }
    } else {
        found = node->filter->FindHash(hash);
    }

    if (!found) {
        return;
    }

    if (node->isLeaf()) {
        candidates.push_back(leaves[node->leafIndex].rowGroup);
        return;
    }

    for (const auto& child : node->children) {
        searchRecursive(child.get(), hash, leaves, candidates, measurement);
    }
}

// ============================================================
// SELECTION VARIANTS
// ============================================================

/// Tree-based candidate selection: traverses all BloomTreeGroups recursively,
/// appends unindexed Row Groups, and returns sorted candidate Row Group IDs.

static std::vector<int> treeRecursiveSelect(
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<Leaf>& leaves,
    const std::vector<int>& missingRowGroups,
    uint64_t hash,
    Measurement* measurement = nullptr) {
    std::vector<int> candidates;
    candidates.reserve(leaves.size() + missingRowGroups.size());

    for (const auto& tree : trees) {
        searchRecursive(tree.root.get(), hash, leaves, candidates, measurement);
    }

    candidates.insert(candidates.end(),
                      missingRowGroups.begin(),
                      missingRowGroups.end());

    if (measurement) {
        const auto start = Clock::now();
        std::sort(candidates.begin(), candidates.end());
        const auto end = Clock::now();
        measurement->sortNs += elapsedNs(start, end);
    } else {
        std::sort(candidates.begin(), candidates.end());
    }

    return candidates;
}

/// Candidate selection algorithms evaluated in the static benchmark.
enum class Variant {
    Flat,
    Recursive
};

/// Dispatches candidate Row Group selection to the specified algorithm variant.
static std::vector<int> selectCandidates(
    Variant variant,
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    uint64_t hash,
    Measurement* measurement = nullptr) {
    switch (variant) {
        case Variant::Flat:
            return flatSelect(leaves, missingRowGroups, hash, measurement);
        case Variant::Recursive:
            return treeRecursiveSelect(trees, leaves, missingRowGroups, hash, measurement);
    }
    return {};
}

static std::string variantName(Variant variant) {
    switch (variant) {
        case Variant::Flat:
            return "Flat";
        case Variant::Recursive:
            return "Tree Recursive";
    }
    return "Unknown";
}

// ============================================================
// LOAD MEMBERSHIP VALUES (DYNAMIC COLUMN INDEX)
// ============================================================
/// Scans the target string column across all Row Groups to build a ground-truth
/// inverted index mapping each distinct key to its containing Row Group IDs.

static bool loadMembership(
    parquet::arrow::FileReader* reader,
    int rowGroupCount,
    int columnIndex,
    const std::string& columnName,
    std::unordered_map<std::string, std::vector<int>>& membership) {
    std::cout << "\nLoading values from column '" << columnName
              << "' (index " << columnIndex << ")..." << std::endl;

    for (int rg = 0; rg < rowGroupCount; ++rg) {
        auto tableResult = reader->ReadRowGroup(rg, std::vector<int>{columnIndex});
        if (!tableResult.ok()) {
            printError(tableResult.status().ToString());
            return false;
        }

        auto table = *tableResult;
        auto column = table->GetColumnByName(columnName);
        if (!column) {
            printError("Column not found in Arrow table: " + columnName);
            return false;
        }

        for (const auto& chunk : column->chunks()) {
            if (chunk->type()->id() != arrow::Type::STRING) {
                printError(columnName + " is not an Arrow STRING column");
                return false;
            }

            auto array = std::static_pointer_cast<arrow::StringArray>(chunk);
            for (int64_t i = 0; i < array->length(); ++i) {
                if (array->IsNull(i)) {
                    continue;
                }

                std::string value = array->GetString(i);
                auto& groups = membership[value];
                if (groups.empty() || groups.back() != rg) {
                    groups.push_back(rg);
                }
            }
        }
    }

    return true;
}

// ============================================================
// CREATE QUERY WORKLOAD
// ============================================================
/// Constructs a balanced, shuffled query workload containing equal numbers of
/// PRESENT_<pct> keys (derived from dataset selectivity) and synthetic ABSENT keys.

static bool createWorkload(
    const std::unordered_map<std::string, std::vector<int>>& membership,
    std::vector<Query>& queries,
    size_t queriesPerCategory,
    int rowGroupCount) {
    std::unordered_map<int, std::vector<std::string>> valuesByGroupCount;

    for (const auto& [value, groups] : membership) {
        valuesByGroupCount[static_cast<int>(groups.size())].push_back(value);
    }

    auto bestIt = valuesByGroupCount.begin();
    for (auto it = valuesByGroupCount.begin(); it != valuesByGroupCount.end(); ++it) {
        if (it->second.size() > bestIt->second.size()) {
            bestIt = it;
        }
    }

    const int actualGroups = bestIt->first;
    auto& pool = bestIt->second;

    if (actualGroups <= 0 || actualGroups > rowGroupCount) {
        printError("Invalid row-group frequency in membership");
        return false;
    }

    const double exactPct = 100.0 * actualGroups / rowGroupCount;
    const int intPct = static_cast<int>(std::llround(exactPct));
    std::string pctLabel;
    if (rowGroupCount * intPct == actualGroups * 100) {
        pctLabel = std::to_string(intPct);
    } else {
        std::ostringstream oss;
        oss.precision(4);
        oss << std::defaultfloat << exactPct;
        pctLabel = oss.str();
    }

    const std::string presentCategory = "PRESENT_" + pctLabel;

    if (pool.size() < queriesPerCategory) {
        printError("Insufficient values for " + presentCategory);
        return false;
    }

    std::mt19937_64 rng(RANDOM_SEED);
    std::shuffle(pool.begin(), pool.end(), rng);

    for (size_t i = 0; i < queriesPerCategory; ++i) {
        queries.push_back({pool[i], presentCategory});
    }

    size_t absentGenerated = 0;
    size_t absentCandidate = 0;

    while (absentGenerated < queriesPerCategory) {
        const std::string value =
            "__ABSENT_QUERY_" + std::to_string(absentCandidate++) + "__";

        if (membership.find(value) != membership.end()) {
            continue;
        }

        queries.push_back({value, "ABSENT"});
        ++absentGenerated;
    }

    std::shuffle(queries.begin(), queries.end(), rng);
    return !queries.empty();
}

/// Precomputes the 64-bit Parquet Bloom filter hash for every query in the workload
/// to isolate pruning latency from string hashing overhead.
static std::vector<PreparedQuery> prepareQueries(
    const std::vector<Query>& queries,
    const std::vector<Leaf>& leaves) {
    std::vector<PreparedQuery> prepared;
    prepared.reserve(queries.size());

    for (const auto& query : queries) {
        PreparedQuery item;
        item.value = query.value;
        item.category = query.category;
        item.hash = queryHash(leaves, query.value);
        prepared.push_back(std::move(item));
    }

    return prepared;
}

static bool sameCandidates(std::vector<int> a, std::vector<int> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

// ============================================================
// STATIC BENCHMARKS
// ============================================================
/// Executes an uninstrumented timed batch of candidate selections for a given variant,
/// using a volatile sink to prevent dead-code elimination.

static double runVariantTimed(
    Variant variant,
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    const std::vector<const PreparedQuery*>& queries) {
    uint64_t checksum = 0;
    const auto start = Clock::now();

    for (const PreparedQuery* query : queries) {
        auto candidates = selectCandidates(
            variant, leaves, trees, missingRowGroups, query->hash);
        checksum += candidates.size();
    }

    const auto end = Clock::now();
    static volatile uint64_t checksumSink = 0;
    checksumSink = checksum;

    return elapsedUs(start, end);
}

/// Executes a single instrumented pass over the query batch to collect node check counts,
/// bytes inspected, and per-stage FindHash/sort nanosecond breakdowns.

static Measurement collectInstrumentation(
    Variant variant,
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    const std::vector<const PreparedQuery*>& queries) {
    Measurement result;

    for (const PreparedQuery* query : queries) {
        auto candidates = selectCandidates(
            variant, leaves, trees, missingRowGroups, query->hash, &result);
        result.candidates += candidates.size();
    }

    return result;
}

static BenchmarkResult runCategoryBenchmark(
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    const std::vector<PreparedQuery>& allQueries,
    const std::string& category,
    int rounds,
    int branchingFactor,
    const TreeStatistics& treeStats,
    uint64_t nativeMemory) {
    BenchmarkResult result;
    std::vector<const PreparedQuery*> selected;

    for (const auto& query : allQueries) {
        if (query.category == category) {
            selected.push_back(&query);
        }
    }

    if (selected.empty()) {
        return result;
    }

    const std::vector<Variant> variants = {
        Variant::Flat,
        Variant::Recursive
    };

    std::vector<std::vector<double>> times(variants.size());

    // Unmeasured warmup pass to stabilize CPU caches and branch predictors.
    for (int round = 0; round < WARMUP_ROUNDS; ++round) {
        for (Variant variant : variants) {
            runVariantTimed(variant, leaves, trees, missingRowGroups, selected);
        }
    }

    // Deterministic per-category RNG used to randomize variant execution order per round.
    std::mt19937_64 rng(
        RANDOM_SEED +
        static_cast<uint64_t>(std::hash<std::string>{}(category)) +
        static_cast<uint64_t>(branchingFactor) * 100003);

    std::vector<size_t> order(variants.size());
    std::iota(order.begin(), order.end(), 0);



    for (int round = 0; round < rounds; ++round) {
        std::shuffle(order.begin(), order.end(), rng);
        for (size_t index : order) {
            times[index].push_back(runVariantTimed(
                variants[index], leaves, trees, missingRowGroups, selected));
        }
    }

    // Verify exact candidate-set equivalence against the Flat baseline.
    std::vector<std::vector<int>> referenceResults;
    referenceResults.reserve(selected.size());
    for (const PreparedQuery* query : selected) {
        referenceResults.push_back(selectCandidates(
            Variant::Flat, leaves, trees, missingRowGroups, query->hash));
    }

    for (size_t v = 1; v < variants.size(); ++v) {
        for (size_t q = 0; q < selected.size(); ++q) {
            auto candidates = selectCandidates(
                variants[v], leaves, trees, missingRowGroups, selected[q]->hash);
            if (!sameCandidates(referenceResults[q], candidates)) {
                result.correct = false;
                printError(variantName(variants[v]) + " candidate mismatch");
                break;
            }
        }
    }

    for (size_t v = 0; v < variants.size(); ++v) {
        VariantResult vr;
        vr.name = variantName(variants[v]);
        vr.medianUs = median(times[v]);
        vr.q1Us = percentile(times[v], 0.25);
        vr.q3Us = percentile(times[v], 0.75);
        vr.instrumentation = collectInstrumentation(
            variants[v], leaves, trees, missingRowGroups, selected);
        result.variants.push_back(std::move(vr));
    }

    std::cout << "\n--- TIMING SUMMARY: " << category
              << " | BF=" << branchingFactor << " ---" << std::endl;
    for (const auto& r : result.variants) {
        std::cout << "  " << std::left << std::setw(18) << r.name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << r.medianUs << " us" << std::endl;
    }

    if (gSelectionCsv.is_open()) {
        const double memoryRatio =
            nativeMemory > 0
                ? static_cast<double>(treeStats.memoryBytes) /
                  static_cast<double>(nativeMemory)
                : 0.0;

        for (const auto& r : result.variants) {
            const auto& m = r.instrumentation;
            gSelectionCsv
                << csvEscape(gCurrentFile) << ','
                << gCurrentRowGroups << ','
                << branchingFactor << ','
                << category << ','
                << csvEscape(r.name) << ','
                << selected.size() << ','
                << r.medianUs << ','
                << r.q1Us << ','
                << r.q3Us << ','
                << m.flatFindHashNs / 1000.0 << ','
                << m.internalFindHashNs / 1000.0 << ','
                << m.leafFindHashNs / 1000.0 << ','
                << m.sortNs / 1000.0 << ','
                << m.internalChecks << ','
                << m.leafChecks << ','
                << m.candidates << ','
                << m.internalPositive << ','
                << m.leafPositive << ','
                << m.internalBytesChecked << ','
                << m.leafBytesChecked << ','
                << m.traversalNs / 1000.0 << ','
                << treeStats.buildTimeUs << ','
                << treeStats.nodes << ','
                << treeStats.memoryBytes << ','
                << nativeMemory << ','
                << memoryRatio << ','
                << (result.correct ? "PASS" : "FAIL")
                << '\n';
        }
        gSelectionCsv.flush();
    }

    if (gLevelCsv.is_open()) {
        for (const auto& r : result.variants) {
            const auto& m = r.instrumentation;
            for (size_t level = 0; level < m.levels.size(); ++level) {
                const auto& stats = m.levels[level];
                gLevelCsv
                    << csvEscape(gCurrentFile) << ','
                    << gCurrentRowGroups << ','
                    << branchingFactor << ','
                    << category << ','
                    << selected.size() << ','
                    << level << ','
                    << stats.visited << ','
                    << stats.positive << ','
                    << stats.childrenScheduled << ','
                    << stats.findHashNs / 1000.0 << ','
                    << stats.traversalNs / 1000.0
                    << '\n';
            }
        }
        gLevelCsv.flush();
    }

    return result;
}

/// Executes one full end-to-end query pass for a selection variant, breaking down
/// latency into candidate selection, Parquet Row Group decoding, and exact string verification.
static bool runE2EVariant(
    Variant variant,
    parquet::arrow::FileReader* reader,
    int columnIndex,
    const std::string& columnName,
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    const std::vector<const PreparedQuery*>& queries,
    E2ERoundResult& result) {
    result = E2ERoundResult{};
    result.matchesPerQuery.reserve(queries.size());

    const auto totalStart = Clock::now();

    for (const PreparedQuery* query : queries) {
        const auto selectionStart = Clock::now();
        auto candidates = selectCandidates(
            variant, leaves, trees, missingRowGroups, query->hash);
        const auto selectionEnd = Clock::now();

        result.selectionUs += elapsedUs(selectionStart, selectionEnd);
        result.candidateRowGroups += candidates.size();

        std::vector<std::shared_ptr<arrow::Table>> tables;
        tables.reserve(candidates.size());

        const auto readStart = Clock::now();
        for (int rg : candidates) {
            auto tableResult = reader->ReadRowGroup(rg, std::vector<int>{columnIndex});
            if (!tableResult.ok()) {
                printError("ReadRowGroup failed: " + tableResult.status().ToString());
                return false;
            }
            tables.push_back(*tableResult);
        }
        const auto readEnd = Clock::now();
        result.readUs += elapsedUs(readStart, readEnd);

        uint64_t queryMatches = 0;
        const auto verificationStart = Clock::now();

        for (const auto& table : tables) {
            auto column = table->GetColumnByName(columnName);
            if (!column) {
                printError("Column not found: " + columnName);
                return false;
            }

            for (const auto& chunk : column->chunks()) {
                auto array = std::static_pointer_cast<arrow::StringArray>(chunk);
                for (int64_t i = 0; i < array->length(); ++i) {
                    if (!array->IsNull(i) && array->GetString(i) == query->value) {
                        ++queryMatches;
                    }
                }
            }
        }

        const auto verificationEnd = Clock::now();
        result.verificationUs += elapsedUs(verificationStart, verificationEnd);
        result.actualMatches += queryMatches;
        result.matchesPerQuery.push_back(queryMatches);
    }

    const auto totalEnd = Clock::now();
    result.totalUs = elapsedUs(totalStart, totalEnd);
    return true;
}

/// Benchmarks Flat vs. Tree Recursive end-to-end query latency across E2E_BENCHMARK_ROUNDS,
/// verifies exact match counts, computes speedup ratios, and writes results to gE2ECsv.
static bool runE2EBenchmark(
    parquet::arrow::FileReader* reader,
    int columnIndex,
    const std::string& columnName,
    const std::vector<Leaf>& leaves,
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<int>& missingRowGroups,
    const std::vector<PreparedQuery>& allQueries,
    const std::string& category,
    int branchingFactor) {
    std::vector<const PreparedQuery*> selected;
    for (const auto& query : allQueries) {
        if (query.category == category) {
            selected.push_back(&query);
        }
    }

    if (selected.empty()) {
        return true;
    }

    if (selected.size() > E2E_QUERIES_PER_CATEGORY) {
        selected.resize(E2E_QUERIES_PER_CATEGORY);
    }

    const std::vector<Variant> variants = {Variant::Flat, Variant::Recursive};

    std::vector<std::vector<double>> totalTimes(variants.size());
    std::vector<std::vector<double>> selectionTimes(variants.size());
    std::vector<std::vector<double>> readTimes(variants.size());
    std::vector<std::vector<double>> verificationTimes(variants.size());

    // Capture ground-truth match counts per query using the Flat baseline.
    E2ERoundResult referenceResult;
    if (!runE2EVariant(Variant::Flat, reader, columnIndex, columnName,
                       leaves, trees, missingRowGroups, selected, referenceResult)) {
        return false;
    }

    for (int round = 0; round < E2E_WARMUP_ROUNDS; ++round) {
        for (Variant variant : variants) {
            E2ERoundResult warmup;
            if (!runE2EVariant(variant, reader, columnIndex, columnName,
                               leaves, trees, missingRowGroups, selected, warmup)) {
                return false;
            }
        }
    }

    bool correctness = true;

    for (int round = 0; round < E2E_BENCHMARK_ROUNDS; ++round) {
        for (size_t index = 0; index < variants.size(); ++index) {
            E2ERoundResult measurement;
            if (!runE2EVariant(variants[index], reader, columnIndex, columnName,
                               leaves, trees, missingRowGroups, selected, measurement)) {
                return false;
            }

            totalTimes[index].push_back(measurement.totalUs);
            selectionTimes[index].push_back(measurement.selectionUs);
            readTimes[index].push_back(measurement.readUs);
            verificationTimes[index].push_back(measurement.verificationUs);

            if (measurement.matchesPerQuery != referenceResult.matchesPerQuery) {
                correctness = false;
            }
        }
    }

    const double flatTotal = median(totalTimes[0]);
    const double treeTotal = median(totalTimes[1]);
    const double flatSelection = median(selectionTimes[0]);
    const double treeSelection = median(selectionTimes[1]);
    const double e2eSpeedup = treeTotal > 0.0 ? flatTotal / treeTotal : 0.0;
    const double selectionSpeedup =
        treeSelection > 0.0 ? flatSelection / treeSelection : 0.0;

    if (gE2ECsv.is_open()) {
        for (size_t i = 0; i < variants.size(); ++i) {
            gE2ECsv
                << csvEscape(gCurrentFile) << ','
                << gCurrentRowGroups << ','
                << branchingFactor << ','
                << category << ','
                << csvEscape(variantName(variants[i])) << ','
                << selected.size() << ','
                << median(totalTimes[i]) << ','
                << median(selectionTimes[i]) << ','
                << median(readTimes[i]) << ','
                << median(verificationTimes[i]) << ','
                << referenceResult.candidateRowGroups << ','
                << referenceResult.actualMatches << ','
                << e2eSpeedup << ','
                << selectionSpeedup << ','
                << (correctness ? "PASS" : "FAIL")
                << '\n';
        }
        gE2ECsv.flush();
    }

    return correctness;
}

// ============================================================
// STREAMING REPLAY BENCHMARK (WARM + COLD DOUBLE BUFFERING)
// ============================================================
/// Replays sequential Row Group closures into HotWarmColdParquetIndex while interleaving
/// concurrent non-blocking queries during background Cold-tier rebuilds, then measures
/// post-compaction median/p95/p99 query latency and verifies exact candidate equivalence.

static bool runStreamingReplayBenchmark(
    parquet::ParquetFileReader* parquetReader,
    int rowGroupCount,
    int columnIndex,
    const std::string& columnName,
    const std::vector<Leaf>& staticLeaves,
    const std::vector<int>& staticMissing,
    const std::vector<PreparedQuery>& allQueries,
    const std::vector<std::string>& categories,
    int branchingFactor = 16,
    size_t warmPromoteThreshold = 64) {
    std::cout << "\n========== STREAMING HOT-WARM-COLD REPLAY BENCHMARK =========="
              << std::endl;
    std::cout << "BF=" << branchingFactor
              << " | Warm promote threshold=" << warmPromoteThreshold
              << " | Row Groups=" << rowGroupCount << std::endl;

    HotWarmColdParquetIndex streamingIndex(
        columnName, /*hotFlushRows=*/1000, branchingFactor, warmPromoteThreshold);

    auto& bloomReader = parquetReader->GetBloomFilterReader();

    std::vector<double> interleaveLatenciesUs;
    interleaveLatenciesUs.reserve(rowGroupCount / 10 + 1);

    /// Simulate streaming ingestion: close Row Groups sequentially into the Warm tier
    /// while background Cold-tier BloomTree rebuilds run asynchronously.
    for (int rg = 0; rg < rowGroupCount; ++rg) {
        auto leaf = StreamingBloomSelector::extractLeafFromRowGroup(
            bloomReader, rg, columnIndex);
        streamingIndex.selector().onRowGroupClosed(rg, std::move(leaf));

        if (!allQueries.empty() && (rg % 10 == 0)) {
            const auto t0 = Clock::now();
            auto candidates =
                streamingIndex.selector().selectCandidates(allQueries[rg % allQueries.size()].hash);
            const auto t1 = Clock::now();
            static volatile size_t sink = 0;
            sink = candidates.size();
            interleaveLatenciesUs.push_back(elapsedUs(t0, t1));
        }
    }

    /// Flush all remaining Warm-tier Row Groups synchronously into the Cold BloomTree.
    streamingIndex.selector().flushWarmToColdSync();

    std::cout << "Background rebuilds triggered: "
              << streamingIndex.selector().rebuildCount()
              << " | Cold RGs: " << streamingIndex.selector().coldSize()
              << " | Warm RGs: " << streamingIndex.selector().warmSize()
              << std::endl;

    bool allCorrect = true;

    for (const auto& category : categories) {
        std::vector<const PreparedQuery*> selected;
        for (const auto& q : allQueries) {
            if (q.category == category) {
                selected.push_back(&q);
            }
        }
        if (selected.empty()) {
            continue;
        }

        std::vector<double> perQueryUs;
        perQueryUs.reserve(selected.size());

        for (const PreparedQuery* q : selected) {
            const auto t0 = Clock::now();
            auto streamCandidates = streamingIndex.selector().selectCandidates(q->hash);
            const auto t1 = Clock::now();
            perQueryUs.push_back(elapsedUs(t0, t1));

            auto refCandidates =
                flatSelect(staticLeaves, staticMissing, q->hash, nullptr);
            if (!sameCandidates(streamCandidates, refCandidates)) {
                allCorrect = false;
                printError("Streaming selector mismatch for query: " + q->value);
            }
        }

        const double med = median(perQueryUs);
        const double p95 = percentile(perQueryUs, 0.95);
        const double p99 = percentile(perQueryUs, 0.99);

        std::cout << "  Category " << std::left << std::setw(12) << category
                  << " | median: " << std::fixed << std::setprecision(2)
                  << med << " us | p95: " << p95 << " us | p99: " << p99 << " us"
                  << std::endl;

        if (gStreamingCsv.is_open()) {
            gStreamingCsv
                << csvEscape(gCurrentFile) << ','
                << gCurrentRowGroups << ','
                << branchingFactor << ','
                << warmPromoteThreshold << ','
                << category << ','
                << selected.size() << ','
                << med << ','
                << p95 << ','
                << p99 << ','
                << streamingIndex.selector().rebuildCount() << ','
                << (allCorrect ? "PASS" : "FAIL")
                << '\n';
            gStreamingCsv.flush();
        }
    }

    return allCorrect;
}

// ============================================================
// PROCESS ONE PARQUET FILE
// ============================================================
/// Opens a Parquet benchmark file, extracts native Row Group Bloom filters, builds
/// ground-truth membership and query workloads, and runs FPP, static, E2E, and streaming benchmarks.

static int runBenchmarkForFile(
    const std::string& filename,
    const std::string& columnName,
    bool selectionOnly,
    bool streamingOnly) {
    gCurrentFile = filename;

    std::cout << "\n========== PARQUET BLOOM TREE BENCHMARK ==========" << std::endl;
    std::cout << "File: " << filename << " | Column: " << columnName << std::endl;

    auto inputResult = arrow::io::ReadableFile::Open(filename);
    if (!inputResult.ok()) {
        printError(inputResult.status().ToString());
        return 1;
    }

    auto readerResult = parquet::arrow::OpenFile(*inputResult, arrow::default_memory_pool());
    if (!readerResult.ok()) {
        printError(readerResult.status().ToString());
        return 1;
    }

    auto reader = std::move(*readerResult);
    auto parquetReader = reader->parquet_reader();
    auto metadata = parquetReader->metadata();

    const int rowGroupCount = metadata->num_row_groups();
    gCurrentRowGroups = rowGroupCount;

    int columnIndex = -1;
    try {
        columnIndex = StreamingBloomSelector::resolveColumnIndex(
            metadata->schema(), columnName);
    } catch (const std::exception& ex) {
        printError(ex.what());
        return 1;
    }

    auto& bloomReader = parquetReader->GetBloomFilterReader();
    std::vector<Leaf> leaves;
    std::vector<int> missingRowGroups;
    uint64_t totalNativeBytes = 0;

    // Extract per-Row-Group Bloom filter bitsets; track unindexed Row Groups separately.
    for (int rg = 0; rg < rowGroupCount; ++rg) {
        auto rgBloom = bloomReader.RowGroup(rg);
        if (!rgBloom) {
            missingRowGroups.push_back(rg);
            continue;
        }

        auto filter = rgBloom->GetColumnBloomFilter(columnIndex);
        if (!filter) {
            missingRowGroups.push_back(rg);
            continue;
        }

        Leaf leaf;
        leaf.rowGroup = rg;
        leaf.nativeFilter = std::move(filter);

        if (!StreamingBloomSelector::extractBitset(
                leaf.nativeFilter.get(), leaf.bits, leaf.bitsetSize)) {
            return 1;
        }

        totalNativeBytes += leaf.bitsetSize;
        leaves.push_back(std::move(leaf));
    }

    if (leaves.empty()) {
        printError("No Bloom filters found for column: " + columnName);
        return 1;
    }

    std::unordered_map<std::string, std::vector<int>> membership;
    if (!loadMembership(reader.get(), rowGroupCount, columnIndex, columnName, membership)) {
        return 1;
    }

    if (!selectionOnly && !streamingOnly) {
        if (!measureEmpiricalFpp(leaves, membership, FPP_QUERIES)) {
            return 1;
        }
    }

    std::vector<Query> queries;
    if (!createWorkload(membership, queries, QUERIES_PER_CATEGORY, rowGroupCount)) {
        return 1;
    }

    auto preparedQueries = prepareQueries(queries, leaves);

    std::string presentCategory;
    for (const auto& q : preparedQueries) {
        if (q.category != "ABSENT") {
            presentCategory = q.category;
            break;
        }
    }

    if (presentCategory.empty()) {
        printError("No PRESENT category found in prepared queries");
        return 1;
    }

    const std::vector<std::string> categories = {presentCategory, "ABSENT"};
    bool allPassed = true;

    if (!streamingOnly) {
        for (int branchingFactor : BRANCHING_FACTORS) {
            std::vector<BloomTreeGroup> trees;
            const TreeStatistics treeStats =
                buildTreeWithStatistics(leaves, branchingFactor, trees);

            for (const auto& category : categories) {
                auto result = runCategoryBenchmark(
                    leaves,
                    trees,
                    missingRowGroups,
                    preparedQueries,
                    category,
                    BENCHMARK_ROUNDS,
                    branchingFactor,
                    treeStats,
                    totalNativeBytes);

                if (!result.correct) {
                    allPassed = false;
                }
            }

            if (!selectionOnly) {
                for (const auto& category : categories) {
                    if (!runE2EBenchmark(reader.get(),
                                         columnIndex,
                                         columnName,
                                         leaves,
                                         trees,
                                         missingRowGroups,
                                         preparedQueries,
                                         category,
                                         branchingFactor)) {
                        allPassed = false;
                    }
                }
            }
        }
    }

    if (!runStreamingReplayBenchmark(parquetReader,
                                     rowGroupCount,
                                     columnIndex,
                                     columnName,
                                     leaves,
                                     missingRowGroups,
                                     preparedQueries,
                                     categories,
                                     /*branchingFactor=*/16,
                                     /*warmPromoteThreshold=*/64)) {
        allPassed = false;
    }

    return allPassed ? 0 : 1;
}



// ============================================================
// ML MINI-BATCH WORKLOAD BENCHMARK (--ml-batch)
// ============================================================

static std::vector<int64_t> loadQueriesBin(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Cannot open query binary file: " + path);
    }
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<int64_t> data(bytes / sizeof(int64_t));
    in.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

static void searchTreeBatchNode(
    const Node* node,
    const std::vector<Leaf>& leaves,
    const std::vector<uint64_t>& incomingHashes,
    std::vector<int>& outRowGroups) {
    if (!node || incomingHashes.empty()) {
        return;
    }

    // Leaf node: probe surviving keys directly against the native Row Group filter
    if (node->leafIndex >= 0) {
        const auto& leaf = leaves[node->leafIndex];
        for (uint64_t h : incomingHashes) {
            if (leaf.nativeFilter->FindHash(h)) {
                outRowGroups.push_back(leaf.rowGroup);
                break;  // Deduplicated on the fly
            }
        }
        return;
    }

    // Internal node: filter out keys absent from this entire subtree
    std::vector<uint64_t> surviving;
    surviving.reserve(incomingHashes.size());
    for (uint64_t h : incomingHashes) {
        if (node->filter->FindHash(h)) {
            surviving.push_back(h);
        }
    }
    if (surviving.empty()) {
        return;
    }

    for (const auto& child : node->children) {
        searchTreeBatchNode(child.get(), leaves, surviving, outRowGroups);
    }
}

static std::vector<int> selectFlatBatchNodes(
    const std::vector<Leaf>& leaves,
    const std::vector<uint64_t>& hashes) {
    std::vector<int> candidates;
    for (const auto& leaf : leaves) {
        for (uint64_t h : hashes) {
            if (leaf.nativeFilter->FindHash(h)) {
                candidates.push_back(leaf.rowGroup);
                break;
            }
        }
    }
    return candidates;
}

static std::vector<int> selectTreeSingleBatchNodes(
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<Leaf>& leaves,
    const std::vector<uint64_t>& hashes) {
    std::vector<int> candidates;
    std::vector<uint64_t> single(1);
    for (uint64_t h : hashes) {
        single[0] = h;
        for (const auto& tree : trees) {
            searchTreeBatchNode(tree.root.get(), leaves, single, candidates);
        }
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    return candidates;
}

static std::vector<int> selectTreeBatchedNodes(
    const std::vector<BloomTreeGroup>& trees,
    const std::vector<Leaf>& leaves,
    const std::vector<uint64_t>& hashes) {
    std::vector<int> candidates;
    for (const auto& tree : trees) {
        searchTreeBatchNode(tree.root.get(), leaves, hashes, candidates);
    }
    if (trees.size() > 1) {
        std::sort(candidates.begin(), candidates.end());
    }
    return candidates;
}

static int runMlBatchBenchmarkForFile(
    const std::string& filePath,
    const std::string& idColumnName,
    const std::string& payloadColumnName,
    const std::vector<int64_t>& queries,
    const std::string& querySplit,
    std::ofstream& outCsv) {

    std::shared_ptr<arrow::io::ReadableFile> infile;
    PARQUET_ASSIGN_OR_THROW(infile, arrow::io::ReadableFile::Open(filePath));

    std::unique_ptr<parquet::arrow::FileReader> reader;
    PARQUET_ASSIGN_OR_THROW(
        reader,
        parquet::arrow::FileReader::Make(
            arrow::default_memory_pool(),
            parquet::ParquetFileReader::Open(infile)));


    auto parquetReader = reader->parquet_reader();
    auto metadata = parquetReader->metadata();
    const int rowGroupCount = metadata->num_row_groups();

    const int idColIdx = StreamingBloomSelector::resolveColumnIndex(
        metadata->schema(), idColumnName);
    int payloadColIdx = -1;
    try {
        payloadColIdx = StreamingBloomSelector::resolveColumnIndex(
            metadata->schema(), payloadColumnName);
    } catch (...) {
        payloadColIdx = -1;
    }

    std::vector<int> colsToRead = {idColIdx};
    if (payloadColIdx >= 0) {
        colsToRead.push_back(payloadColIdx);
    }

    auto& bloomReader = parquetReader->GetBloomFilterReader();
    std::vector<Leaf> leaves;
    leaves.reserve(rowGroupCount);

    for (int rg = 0; rg < rowGroupCount; ++rg) {
        auto rgBloom = bloomReader.RowGroup(rg);
        if (!rgBloom) continue;
        auto filter = rgBloom->GetColumnBloomFilter(idColIdx);
        if (!filter) continue;

        Leaf leaf;
        leaf.rowGroup = rg;
        leaf.nativeFilter = std::move(filter);
        if (!StreamingBloomSelector::extractBitset(
                leaf.nativeFilter.get(), leaf.bits, leaf.bitsetSize)) {
            printError("Failed to extract bitset for RG " + std::to_string(rg));
            return 1;
        }
        leaves.push_back(std::move(leaf));
    }

    if (leaves.empty()) {
        printError("No Bloom filters found in " + filePath);
        return 1;
    }

    const auto trees = buildTrees(leaves, /*branchingFactor=*/16);

    // Precompute 64-bit Parquet hashes for INT64 doc_ids
    std::vector<uint64_t> allHashes;
    allHashes.reserve(queries.size());
    for (int64_t id : queries) {
        allHashes.push_back(leaves.front().nativeFilter->Hash(id));
    }

    const std::vector<size_t> batchSizes = {1, 32, 128, 512, 2048};
    const std::vector<std::string> methods = {
        "FlatScan",
        "BloomTreeSingle",
        "BloomTreeBatched"
    };

    for (size_t batchSize : batchSizes) {
        const size_t maxBatches = std::min<size_t>(50, allHashes.size() / batchSize);
        if (maxBatches == 0) continue;

        for (const auto& method : methods) {
            double sumSelectionUs = 0.0;
            double sumReadUs = 0.0;
            double sumVerifyUs = 0.0;
            double sumCandidateRgs = 0.0;

            for (size_t b = 0; b < maxBatches; ++b) {
                const size_t offset = b * batchSize;
                std::vector<uint64_t> batchHashes(
                    allHashes.begin() + offset,
                    allHashes.begin() + offset + batchSize);
                std::unordered_set<int64_t> batchIdSet(
                    queries.begin() + offset,
                    queries.begin() + offset + batchSize);

                // 1. Index Selection Phase
                const auto selStart = Clock::now();
                std::vector<int> candidates;
                if (method == "FlatScan") {
                    candidates = selectFlatBatchNodes(leaves, batchHashes);
                } else if (method == "BloomTreeSingle") {
                    candidates = selectTreeSingleBatchNodes(trees, leaves, batchHashes);
                } else {
                    candidates = selectTreeBatchedNodes(trees, leaves, batchHashes);
                }
                const auto selEnd = Clock::now();
                sumSelectionUs += elapsedUs(selStart, selEnd);
                sumCandidateRgs += static_cast<double>(candidates.size());

                // 2. Parquet Row Group Read & Decompression Phase
                std::vector<std::shared_ptr<arrow::Table>> tables;
                tables.reserve(candidates.size());
                const auto readStart = Clock::now();
                for (int rg : candidates) {
                    auto tableRes = reader->ReadRowGroup(rg, colsToRead);
                    if (!tableRes.ok()) {
                        printError("ReadRowGroup failed: " + tableRes.status().ToString());
                        return 1;
                    }
                    tables.push_back(*tableRes);
                }
                const auto readEnd = Clock::now();
                sumReadUs += elapsedUs(readStart, readEnd);

                // 3. Exact Arrow Verification Phase (filter INT64 doc_ids)
                volatile uint64_t matchedRows = 0;
                const auto verStart = Clock::now();
                for (const auto& tbl : tables) {
                    auto chunked = tbl->column(0);
                    for (int c = 0; c < chunked->num_chunks(); ++c) {
                        auto arr = std::static_pointer_cast<arrow::Int64Array>(chunked->chunk(c));
                        const int64_t* rawVals = arr->raw_values();
                        const int64_t len = arr->length();
                        for (int64_t r = 0; r < len; ++r) {
                            if (batchIdSet.count(rawVals[r])) {
                                matchedRows = matchedRows + 1;
                            }
                        }
                    }
                }
                const auto verEnd = Clock::now();
                sumVerifyUs += elapsedUs(verStart, verEnd);
            }

            const double avgSelUs = sumSelectionUs / maxBatches;
            const double avgReadUs = sumReadUs / maxBatches;
            const double avgVerUs = sumVerifyUs / maxBatches;
            const double avgTotalUs = avgSelUs + avgReadUs + avgVerUs;
            const double avgCands = sumCandidateRgs / maxBatches;
            const double samplesPerSec = (static_cast<double>(batchSize) / avgTotalUs) * 1e6;

            outCsv << filePath << ','
                   << querySplit << ','
                   << method << ','
                   << batchSize << ','
                   << avgCands << ','
                   << avgSelUs << ','
                   << avgReadUs << ','
                   << avgVerUs << ','
                   << avgTotalUs << ','
                   << samplesPerSec << '\n';
            outCsv.flush();

            std::cout << "[" << filePath << " | " << querySplit
                      << " | M=" << batchSize << " | " << method << "] "
                      << "cands=" << avgCands
                      << " sel=" << avgSelUs << "us"
                      << " read=" << avgReadUs << "us"
                      << " total=" << avgTotalUs << "us"
                      << " (" << static_cast<uint64_t>(samplesPerSec) << " samples/s)\n";
        }
    }
    return 0;
}


// ============================================================
// MAIN
// ============================================================

int main(int argc, char** argv) {
    const std::vector<std::string> defaultFiles = {
        "test_10m_rg100_fpp0p005.parquet",
        "test_10m_rg500_fpp0p005.parquet",
        "test_10m_rg1000_fpp0p005.parquet",
        "test_10m_rg5000_fpp0p005.parquet",
        "test_10m_rg10000_fpp0p005.parquet"
    };

    bool selectionOnly = false;
    bool streamingOnly = false;
    bool mlBatchOnly = false;
    std::string columnName = "username";
    std::vector<std::string> files;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--selection-only") {
            selectionOnly = true;
        } else if (arg == "--streaming-only") {
            streamingOnly = true;
        } else if (arg == "--ml-batch") {
            mlBatchOnly = true;
        } else if (arg == "--column" && i + 1 < argc) {
            columnName = argv[++i];
        } else {
            files.push_back(arg);
        }
    }

    if (mlBatchOnly) {
        std::ofstream mlCsv("ml_batch_results.csv");
        mlCsv << "file,split,method,batch_size,candidate_rgs,selection_us,parquet_read_us,arrow_verify_us,total_us,samples_per_sec\n";
        const auto presentQueries = loadQueriesBin("queries_present.bin");
        const auto absentQueries = loadQueriesBin("queries_absent.bin");
        const std::vector<std::string> mlFiles = files.empty() ? std::vector<std::string>{
            "w1_msmarco_clustered_fpp0p0001.parquet",
            "w2_msmarco_dispersed_fpp0p0001.parquet",
            "w4_msmarco_dispersed_fpp0p005.parquet"
        } : files;

        for (const auto& f : mlFiles) {
            if (runMlBatchBenchmarkForFile(f, "doc_id", "embedding", presentQueries, "PRESENT", mlCsv) != 0) return 1;
            if (runMlBatchBenchmarkForFile(f, "doc_id", "embedding", absentQueries, "ABSENT", mlCsv) != 0) return 1;
        }
        return 0;
    }

    if (files.empty()) {
        files = defaultFiles;
    }

    gSelectionCsv.open("selection_results.csv");
    gE2ECsv.open("e2e_results.csv");
    gFppCsv.open("fpp_results.csv");
    gStreamingCsv.open("streaming_results.csv");

    const std::string levelCsvPath = "tree_level_instrumentation.csv";
    const bool writeLevelHeader =
        !std::filesystem::exists(levelCsvPath) ||
        std::filesystem::file_size(levelCsvPath) == 0;
    gLevelCsv.open(levelCsvPath, std::ios::out | std::ios::app);

    if (!gSelectionCsv.is_open() || !gE2ECsv.is_open() ||
        !gLevelCsv.is_open() || !gFppCsv.is_open() || !gStreamingCsv.is_open()) {
        std::cerr << "ERROR: Cannot open CSV output files." << std::endl;
        return 1;
    }

    writeSelectionCsvHeader();
    writeE2ECsvHeader();
    if (writeLevelHeader) {
        writeLevelCsvHeader();
    }
    writeFppCsvHeader();
    writeStreamingCsvHeader();

    bool allPassed = true;

    for (const auto& file : files) {
        if (runBenchmarkForFile(file, columnName, selectionOnly, streamingOnly) != 0) {
            allPassed = false;
        }
    }

    return allPassed ? 0 : 1;
}
