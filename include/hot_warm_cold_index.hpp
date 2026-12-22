#pragma once

#include "streaming_bloom_selector.hpp"

#include <parquet/file_reader.h>
#include <parquet/metadata.h>

#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

/// Coordinates a three-tier (Hot-Warm-Cold) index for streaming Parquet ingestion,
/// combining an in-memory key set for open buffers with hierarchical Bloom filter
/// pruning over closed Row Groups.
class HotWarmColdParquetIndex {
public:
    HotWarmColdParquetIndex(std::string columnName,
                            size_t hotFlushRows = 1000,
                            int branchingFactor = 16,
                            size_t warmPromoteThreshold = 64)
        : columnName_(std::move(columnName)),
          hotFlushRows_(hotFlushRows),
          selector_(branchingFactor, warmPromoteThreshold) {}

    /// Write path: registers a key in the active in-memory buffer (Hot tier).
    void ingestKey(const std::string& key) {
        std::unique_lock<std::shared_mutex> lock(hotMtx_);
        hotKeys_.insert(key);
        ++hotRowCount_;
    }

    /// Returns true when the Hot buffer has reached the Row Group flush threshold.
    bool shouldFlushHot() const {
        std::shared_lock<std::shared_mutex> lock(hotMtx_);
        return hotRowCount_ >= hotFlushRows_;
    }

    /// Invoked after the Hot buffer is materialized into a new Parquet Row Group.
    /// Extracts the persisted Bloom filter and promotes the Row Group to the Warm tier.
    void onRowGroupFlushed(parquet::ParquetFileReader& parquetReader,
                           int newRowGroupId) {
        const int colIdx = StreamingBloomSelector::resolveColumnIndex(
            parquetReader.metadata()->schema(), columnName_);

        auto leaf = StreamingBloomSelector::extractLeafFromRowGroup(
            parquetReader.GetBloomFilterReader(), newRowGroupId, colIdx);

        // Critical ordering: register the Row Group in the Warm tier before clearing
        // the Hot buffer so concurrent queries never miss keys in transit.
        selector_.onRowGroupClosed(newRowGroupId, std::move(leaf));

        {
            std::unique_lock<std::shared_mutex> lock(hotMtx_);
            hotKeys_.clear();
            hotRowCount_ = 0;
        }
    }

    struct LookupPlan {
        bool foundInHot = false;
        std::vector<int> candidateRowGroups; // Candidate Row Group IDs from Warm + Cold tiers
    };

    /// Read path: checks exact membership in the Hot buffer and collects candidate
    /// persisted Row Groups from the Warm and Cold tiers.
    LookupPlan query(const std::string& key) const {
        LookupPlan plan;
        {
            std::shared_lock<std::shared_mutex> lock(hotMtx_);
            plan.foundInHot = (hotKeys_.find(key) != hotKeys_.end());
        }

        const uint64_t hash = selector_.computeHash(key);
        plan.candidateRowGroups = selector_.selectCandidates(hash);
        return plan;
    }

    StreamingBloomSelector& selector() {
        return selector_;
    }

    const StreamingBloomSelector& selector() const {
        return selector_;
    }

private:
    const std::string columnName_;
    const size_t hotFlushRows_;

    mutable std::shared_mutex hotMtx_;
    std::unordered_set<std::string> hotKeys_;
    size_t hotRowCount_ = 0;

    StreamingBloomSelector selector_;
};