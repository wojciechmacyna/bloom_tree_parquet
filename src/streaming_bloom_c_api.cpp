#include "streaming_bloom_selector.hpp"

#include <arrow/io/file.h>
#include <parquet/file_reader.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct StreamingContext {
    std::unique_ptr<parquet::ParquetFileReader> reader;
    parquet::BloomFilterReader* bloomReader = nullptr;
    int columnIndex = -1;
    std::unique_ptr<StreamingBloomSelector> selector;
};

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
    try {
        auto ctx = std::make_unique<StreamingContext>();
        ctx->reader = parquet::ParquetFileReader::OpenFile(parquet_path, /*memory_map=*/true);
        ctx->columnIndex = StreamingBloomSelector::resolveColumnIndex(
            ctx->reader->metadata()->schema(), col_name);
        ctx->bloomReader = &ctx->reader->GetBloomFilterReader();
        ctx->selector = std::make_unique<StreamingBloomSelector>(
            branching_factor, static_cast<size_t>(warm_threshold));
        return ctx.release();
    } catch (...) {
        return nullptr;
    }
}

EXPORT void streaming_bloom_on_rg_closed(void* handle, int rg_index) {
    if (!handle) return;
    auto* ctx = static_cast<StreamingContext*>(handle);
    auto leaf = StreamingBloomSelector::extractLeafFromRowGroup(
        *ctx->bloomReader, rg_index, ctx->columnIndex);
    ctx->selector->onRowGroupClosed(rg_index, std::move(leaf));
}

EXPORT void streaming_bloom_flush_sync(void* handle) {
    if (!handle) return;
    static_cast<StreamingContext*>(handle)->selector->flushWarmToColdSync();
}

EXPORT int streaming_bloom_query_batch(void* handle,
                                       const int64_t* keys,
                                       int num_keys,
                                       int* out_rgs,
                                       int max_out) {
    if (!handle || !keys || num_keys <= 0 || !out_rgs || max_out <= 0) {
        return 0;
    }
    auto* ctx = static_cast<StreamingContext*>(handle);

    std::vector<uint64_t> hashes;
    hashes.reserve(num_keys);
    for (int i = 0; i < num_keys; ++i) {
        hashes.push_back(ctx->selector->computeHashInt64(keys[i]));
    }

    std::vector<int> rgs = ctx->selector->selectCandidatesBatch(hashes);
    const int count = static_cast<int>(std::min<size_t>(rgs.size(), max_out));
    std::memcpy(out_rgs, rgs.data(), count * sizeof(int));
    return count;
}

EXPORT uint64_t streaming_bloom_rebuild_count(void* handle) {
    if (!handle) return 0;
    return static_cast<StreamingContext*>(handle)->selector->rebuildCount();
}

EXPORT void streaming_bloom_destroy(void* handle) {
    delete static_cast<StreamingContext*>(handle);
}

} // extern "C"