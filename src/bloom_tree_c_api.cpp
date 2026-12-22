// src/bloom_tree_c_api.cpp
#include <arrow/io/file.h>
#include <parquet/arrow/reader.h>
#include <parquet/bloom_filter.h>
#include <parquet/bloom_filter_reader.h>
#include <parquet/file_reader.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "include/streaming_bloom_selector.hpp"

namespace {

struct LeafNode {
    int rowGroup;
    std::unique_ptr<parquet::BloomFilter> nativeFilter;
    std::vector<uint8_t> bits;
    uint32_t bitsetSize = 0;
};

struct TreeNode {
    int leafIndex = -1;
    std::unique_ptr<parquet::BlockSplitBloomFilter> filter;
    std::vector<std::unique_ptr<TreeNode>> children;
};

std::unique_ptr<TreeNode> buildSubtree(
    const std::vector<LeafNode>& leaves,
    const std::vector<int>& idx,
    size_t begin,
    size_t end,
    int branching) {
    auto node = std::make_unique<TreeNode>();
    if (end - begin == 1) {
        node->leafIndex = idx[begin];
        return node;
    }
    const size_t count = end - begin;
    const size_t childCount = std::min<size_t>(branching, count);
    const size_t base = count / childCount;
    const size_t rem = count % childCount;
    size_t pos = begin;
    for (size_t i = 0; i < childCount; ++i) {
        size_t len = base + (i < rem ? 1 : 0);
        node->children.push_back(buildSubtree(leaves, idx, pos, pos + len, branching));
        pos += len;
    }
    const uint32_t sz = leaves[idx[begin]].bitsetSize;
    std::vector<uint8_t> agg(sz, 0);
    for (size_t i = begin; i < end; ++i) {
        const auto& b = leaves[idx[i]].bits;
        for (uint32_t j = 0; j < sz; ++j) agg[j] |= b[j];
    }
    node->filter = std::make_unique<parquet::BlockSplitBloomFilter>();
    node->filter->Init(agg.data(), sz);
    return node;
}

void queryBatched(
    const TreeNode* node,
    const std::vector<LeafNode>& leaves,
    const std::vector<uint64_t>& hashes,
    std::vector<int>& outRgs) {
    if (!node || hashes.empty()) return;
    if (node->leafIndex >= 0) {
        const auto& leaf = leaves[node->leafIndex];
        for (uint64_t h : hashes) {
            if (leaf.nativeFilter->FindHash(h)) {
                outRgs.push_back(leaf.rowGroup);
                break;
            }
        }
        return;
    }
    std::vector<uint64_t> surviving;
    surviving.reserve(hashes.size());
    for (uint64_t h : hashes) {
        if (node->filter->FindHash(h)) surviving.push_back(h);
    }
    if (surviving.empty()) return;
    for (const auto& ch : node->children) {
        queryBatched(ch.get(), leaves, surviving, outRgs);
    }
}

struct Handle {
    std::vector<LeafNode> leaves;
    std::unique_ptr<TreeNode> root;
    std::vector<int> lastResult;
};

}  // namespace

extern "C" {

void* bt_create(const char* parquet_path, const char* col_name, int branching) {
    auto infileRes = arrow::io::ReadableFile::Open(parquet_path);
    if (!infileRes.ok()) return nullptr;
    auto pqReader = parquet::ParquetFileReader::Open(*infileRes);
    auto meta = pqReader->metadata();
    const int colIdx = StreamingBloomSelector::resolveColumnIndex(meta->schema(), col_name);
    auto& bloomReader = pqReader->GetBloomFilterReader();

    auto* h = new Handle();
    const int numRgs = meta->num_row_groups();
    std::vector<int> indices;
    for (int rg = 0; rg < numRgs; ++rg) {
        auto rgBloom = bloomReader.RowGroup(rg);
        if (!rgBloom) continue;
        auto flt = rgBloom->GetColumnBloomFilter(colIdx);
        if (!flt) continue;
        LeafNode leaf;
        leaf.rowGroup = rg;
        leaf.nativeFilter = std::move(flt);
        StreamingBloomSelector::extractBitset(leaf.nativeFilter.get(), leaf.bits, leaf.bitsetSize);
        indices.push_back(static_cast<int>(h->leaves.size()));
        h->leaves.push_back(std::move(leaf));
    }
    if (h->leaves.empty()) {
        delete h;
        return nullptr;
    }
    h->root = buildSubtree(h->leaves, indices, 0, indices.size(), branching);
    return h;
}

int bt_select_batch(void* ptr, const int64_t* ids, int count, const int** out_rgs) {
    auto* h = static_cast<Handle*>(ptr);
    std::vector<uint64_t> hashes(count);
    for (int i = 0; i < count; ++i) {
        hashes[i] = h->leaves[0].nativeFilter->Hash(ids[i]);
    }
    h->lastResult.clear();
    queryBatched(h->root.get(), h->leaves, hashes, h->lastResult);
    *out_rgs = h->lastResult.data();
    return static_cast<int>(h->lastResult.size());
}

void bt_destroy(void* ptr) {
    delete static_cast<Handle*>(ptr);
}

}  // extern "C"

// ============================================================================
// 2. Eksport C API dla Python ctypes (dodaj do pliku z eksportami C)
// ============================================================================
extern "C" {

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

EXPORT void* streaming_bloom_create(const char* parquet_path,
                                    const char* col_name,
                                    int warm_threshold,
                                    int branching_factor) {
    // Inicjalizacja pustego selektora strumieniowego gotowego na replay/ingestię
    return new StreamingBloomSelector(parquet_path, col_name, warm_threshold, branching_factor);
}

EXPORT void streaming_bloom_on_rg_closed(void* handle, int rg_index) {
    auto* sel = static_cast<StreamingBloomSelector*>(handle);
    sel->onRowGroupClosed(rg_index);
}

EXPORT void streaming_bloom_flush_sync(void* handle) {
    auto* sel = static_cast<StreamingBloomSelector*>(handle);
    sel->flushWarmToColdSync();
}

EXPORT int streaming_bloom_query_batch(void* handle,
                                       const int64_t* keys,
                                       int num_keys,
                                       int* out_rgs,
                                       int max_out) {
    auto* sel = static_cast<StreamingBloomSelector*>(handle);
    std::vector<uint64_t> hashes;
    hashes.reserve(num_keys);
    for (int i = 0; i < num_keys; ++i) {
        // Użyj tej samej funkcji xxHash64, której używa Parquet BlockSplitBloomFilter
        hashes.push_back(sel->hashInt64(keys[i]));
    }

    std::vector<int> rgs = sel->selectCandidatesBatch(hashes);
    int count = static_cast<int>(std::min<size_t>(rgs.size(), max_out));
    std::memcpy(out_rgs, rgs.data(), count * sizeof(int));
    return count;
}

EXPORT void streaming_bloom_destroy(void* handle) {
    delete static_cast<StreamingBloomSelector*>(handle);
}

} // extern "C"