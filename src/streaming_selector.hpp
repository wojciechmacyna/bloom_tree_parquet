#pragma once

#include "bloom_tree.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

/// Immutable point-in-time view of Warm and Cold filter tiers.
/// Published atomically by background worker threads via Double Buffering.
struct IndexSnapshot {
    std::shared_ptr<const BloomTreeSelector> cold_tree;
    std::vector<std::shared_ptr<const BloomLeaf>> cold_leaves;
    std::vector<std::shared_ptr<const BloomLeaf>> warm_leaves;
    std::vector<int> missing_filter_rgs;  // RGs lacking Bloom filters (zero false negatives)
};

/// Three-tier streaming Bloom index:
///   1. HOT:  In-memory unordered_set tracking keys in the open, unflushed RecordBatch.
///   2. WARM: Recently flushed Row Groups (< warm_threshold), scanned linearly (Flat).
///   3. COLD: Archived Row Groups indexed by a background-built BloomTree (BF=16).
class StreamingBloomSelector {
public:
    explicit StreamingBloomSelector(size_t warm_threshold = 64, int branching_factor = 16)
        : warm_threshold_(warm_threshold),
          bf_(branching_factor),
          snapshot_(std::make_shared<IndexSnapshot>()) {}

    /// Records a key arriving in the active Hot batch prior to Parquet flush.
    void ingestHotKey(const std::string& key) {
        std::lock_guard<std::mutex> lock(hot_mtx_);
        hot_keys_.insert(key);
    }

    /// Commits a newly closed Row Group: appends to Warm BEFORE clearing Hot
    /// so concurrent readers never miss keys mid-flush.
    void onRowGroupFlushed(std::shared_ptr<const BloomLeaf> new_leaf,
                           bool has_bloom_filter) {
        bool trigger_rebuild = false;
        {
            std::lock_guard<std::mutex> state_lock(state_mtx_);
            auto next = std::make_shared<IndexSnapshot>(*snapshot_);

            if (has_bloom_filter) {
                next->warm_leaves.push_back(std::move(new_leaf));
            } else {
                next->missing_filter_rgs.push_back(new_leaf->row_group);
            }

            if (next->warm_leaves.size() >= warm_threshold_ && !rebuild_in_flight_.exchange(true)) {
                trigger_rebuild = true;
            }
            std::atomic_store(&snapshot_, std::shared_ptr<const IndexSnapshot>(next));
        }

        // Clear Hot buffer only after the flushed Row Group is visible in Warm
        {
            std::lock_guard<std::mutex> hot_lock(hot_mtx_);
            hot_keys_.clear();
        }

        if (trigger_rebuild) {
            scheduleBackgroundColdRebuild();
        }
    }

    /// Lock-free query path across Cold (BloomTree) and Warm (Flat) tiers.
    std::vector<int> selectCandidates(uint64_t hash) const {
        auto snap = std::atomic_load(&snapshot_);

        std::vector<int> candidates;
        candidates.reserve(snap->warm_leaves.size() + 16);

        // 1. Cold tier: O(log_BF N) hierarchical pruning
        if (snap->cold_tree) {
            auto cold_hits = snap->cold_tree->selectTree(hash);
            candidates.insert(candidates.end(), cold_hits.begin(), cold_hits.end());
        }

        // 2. Warm tier: fast linear scan over the newest < 64 Row Groups
        for (const auto& leaf : snap->warm_leaves) {
            if (leaf->filter->FindHash(hash)) {
                candidates.push_back(leaf->row_group);
            }
        }

        // 3. Always include Row Groups without Bloom filters to guarantee recall
        candidates.insert(candidates.end(),
                          snap->missing_filter_rgs.begin(),
                          snap->missing_filter_rgs.end());

        std::sort(candidates.begin(), candidates.end());
        return candidates;
    }

    virtual std::vector<int> selectCandidatesBatch(const std::vector<uint64_t>& hashes) const {
    std::vector<int> res;
    for (uint64_t h : hashes) {
        auto c = selectCandidates(h);
        res.insert(res.end(), c.begin(), c.end());
    }
    std::sort(res.begin(), res.end());
    res.erase(std::unique(res.begin(), res.end()), res.end());
    return res;
}

private:
    size_t warm_threshold_;
    int bf_;
    mutable std::mutex hot_mtx_;
    std::unordered_set<std::string> hot_keys_;

    std::mutex state_mtx_;
    std::shared_ptr<const IndexSnapshot> snapshot_;
    std::atomic<bool> rebuild_in_flight_{false};

    /// Promotes Warm leaves into a rebuilt Cold BloomTree off the critical path.
    void scheduleBackgroundColdRebuild() {
        std::thread([this]() {
            auto base = std::atomic_load(&snapshot_);
            std::vector<std::shared_ptr<const BloomLeaf>> promoted = base->cold_leaves;
            promoted.insert(promoted.end(),
                            base->warm_leaves.begin(),
                            base->warm_leaves.end());

            // Build new BloomTree outside any lock
            auto new_tree = std::make_shared<BloomTreeSelector>(bf_);
            std::vector<BloomLeaf> leaf_copies;
            leaf_copies.reserve(promoted.size());
            for (const auto& ptr : promoted) {
                BloomLeaf copy;
                copy.row_group = ptr->row_group;
                copy.raw_bitset = ptr->raw_bitset;
                copy.filter = deserializeFilter(copy.raw_bitset);
                leaf_copies.push_back(std::move(copy));
            }
            new_tree->build(std::move(leaf_copies));

            // Atomically swap snapshot while preserving any Warm leaves flushed during build
            {
                std::lock_guard<std::mutex> lock(state_mtx_);
                auto next = std::make_shared<IndexSnapshot>(*snapshot_);
                const size_t promoted_warm_count = base->warm_leaves.size();
                next->cold_tree = std::move(new_tree);
                next->cold_leaves = std::move(promoted);
                next->warm_leaves.erase(
                    next->warm_leaves.begin(),
                    next->warm_leaves.begin() + static_cast<ptrdiff_t>(promoted_warm_count));
                std::atomic_store(&snapshot_, std::shared_ptr<const IndexSnapshot>(next));
            }
            rebuild_in_flight_.store(false);
        }).detach();
    }

    static std::unique_ptr<parquet::BlockSplitBloomFilter> deserializeFilter(
        const std::vector<uint8_t>& bytes);
};
