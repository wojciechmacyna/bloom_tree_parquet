#pragma once

#include <parquet/bloom_filter.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

/// Leaf entry wrapping a native Parquet Row Group Bloom filter.
struct BloomLeaf {
    int row_group;
    std::unique_ptr<parquet::BlockSplitBloomFilter> filter;
    std::vector<uint8_t> raw_bitset;  // Backing byte buffer for bitwise OR aggregation
};

/// Internal tree node storing the materialized bitwise OR of its children.
struct BloomNode {
    bool is_leaf_parent = false;
    int leaf_start = 0;
    int leaf_end = 0;
    std::unique_ptr<parquet::BlockSplitBloomFilter> aggregate_filter;
    std::vector<uint8_t> aggregate_bitset;
    std::vector<std::unique_ptr<BloomNode>> children;
};

/// Multiway Bloom filter hierarchy built bottom-up over Parquet Row Group filters.
class BloomTreeSelector {
public:
    explicit BloomTreeSelector(int branching_factor = 16)
        : bf_(branching_factor) {}

    /// Builds the multiway hierarchy from materialized leaf bitsets.
    /// Internal nodes aggregate child bitsets via 64-bit word-wise bitwise OR.
    void build(std::vector<BloomLeaf>&& leaves) {
        leaves_ = std::move(leaves);
        if (leaves_.empty()) return;

        // Level 1: internal nodes covering contiguous spans of `bf_` leaves
        std::vector<std::unique_ptr<BloomNode>> current_level;
        for (int i = 0; i < static_cast<int>(leaves_.size()); i += bf_) {
            int end = std::min(i + bf_, static_cast<int>(leaves_.size()));
            auto node = std::make_unique<BloomNode>();
            node->is_leaf_parent = true;
            node->leaf_start = i;
            node->leaf_end = end;
            node->aggregate_bitset = leaves_[i].raw_bitset;

            for (int j = i + 1; j < end; ++j) {
                bitwiseOrInPlace(node->aggregate_bitset, leaves_[j].raw_bitset);
            }
            node->aggregate_filter = deserializeFilter(node->aggregate_bitset);
            current_level.push_back(std::move(node));
        }

        // Recursively group internal nodes bottom-up until a single root remains
        while (current_level.size() > 1) {
            std::vector<std::unique_ptr<BloomNode>> next_level;
            for (size_t i = 0; i < current_level.size(); i += bf_) {
                size_t end = std::min(i + static_cast<size_t>(bf_), current_level.size());
                auto parent = std::make_unique<BloomNode>();
                parent->is_leaf_parent = false;
                parent->aggregate_bitset = current_level[i]->aggregate_bitset;

                for (size_t j = i + 1; j < end; ++j) {
                    bitwiseOrInPlace(parent->aggregate_bitset,
                                     current_level[j]->aggregate_bitset);
                }
                parent->aggregate_filter = deserializeFilter(parent->aggregate_bitset);

                for (size_t j = i; j < end; ++j) {
                    parent->children.push_back(std::move(current_level[j]));
                }
                next_level.push_back(std::move(parent));
            }
            current_level = std::move(next_level);
        }

        root_ = std::move(current_level[0]);
    }

    /// Baseline Flat scan: linearly probes every Row Group Bloom filter (O(N)).
    std::vector<int> selectFlat(uint64_t hash) const {
        std::vector<int> candidates;
        for (const auto& leaf : leaves_) {
            if (leaf.filter->FindHash(hash)) {
                candidates.push_back(leaf.row_group);
            }
        }
        return candidates;
    }

    /// Hierarchical BloomTree lookup: prunes entire subtrees whenever an internal
    /// bitwise-OR filter returns false.
    std::vector<int> selectTree(uint64_t hash) const {
        std::vector<int> candidates;
        if (root_) {
            searchRecursive(root_.get(), hash, candidates);
        }
        return candidates;
    }


    /// Baseline Flat batch scan: checks each leaf filter against active hashes.
    std::vector<int> selectFlatBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (hashes.empty()) return candidates;
        for (const auto& leaf : leaves_) {
            for (uint64_t h : hashes) {
                if (leaf.filter->FindHash(h)) {
                    candidates.push_back(leaf.row_group);
                    break;
                }
            }
        }
        return candidates;
    }

    /// Naive baseline: runs M independent single-key tree lookups + deduplication.
    std::vector<int> selectTreeSingleBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (!root_ || hashes.empty()) return candidates;
        for (uint64_t h : hashes) {
            searchRecursive(root_.get(), h, candidates);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        return candidates;
    }

    /// BloomTree-ML: Batched multi-key top-down traversal.
    std::vector<int> selectBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (!root_ || hashes.empty()) return candidates;
        searchBatchRecursive(root_.get(), hashes, candidates);
        return candidates;
    }

    /// Baseline Flat batch scan: checks each leaf filter against active hashes.
    /// Checking leaf-outer / hash-inner avoids post-hoc deduplication of Row Groups.
    std::vector<int> selectFlatBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (hashes.empty()) return candidates;
        for (const auto& leaf : leaves_) {
            for (uint64_t h : hashes) {
                if (leaf.filter->FindHash(h)) {
                    candidates.push_back(leaf.row_group);
                    break;  // Row group already selected for this mini-batch
                }
            }
        }
        return candidates;
    }

    /// Naive baseline: runs M independent single-key tree lookups + deduplication.
    std::vector<int> selectTreeSingleBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (!root_ || hashes.empty()) return candidates;
        for (uint64_t h : hashes) {
            searchRecursive(root_.get(), h, candidates);
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        return candidates;
    }

    /// BloomTree-ML: Batched multi-key top-down traversal.
    /// Amortizes cache misses by probing all surviving keys against each visited
    /// node's filter before descending, yielding deduplicated row groups in order.
    std::vector<int> selectBatch(const std::vector<uint64_t>& hashes) const {
        std::vector<int> candidates;
        if (!root_ || hashes.empty()) return candidates;
        searchBatchRecursive(root_.get(), hashes, candidates);
        return candidates;
    }

private:
    int bf_;
    std::vector<BloomLeaf> leaves_;
    std::unique_ptr<BloomNode> root_;

    void searchBatchRecursive(const BloomNode* node,
                              const std::vector<uint64_t>& incoming_hashes,
                              std::vector<int>& out) const {
        std::vector<uint64_t> surviving;
        surviving.reserve(incoming_hashes.size());
        for (uint64_t h : incoming_hashes) {
            if (node->aggregate_filter->FindHash(h)) {
                surviving.push_back(h);
            }
        }
        if (surviving.empty()) {
            return;
        }
        if (node->is_leaf_parent) {
            for (int i = node->leaf_start; i < node->leaf_end; ++i) {
                for (uint64_t h : surviving) {
                    if (leaves_[i].filter->FindHash(h)) {
                        out.push_back(leaves_[i].row_group);
                        break;
                    }
                }
            }
            return;
        }
        for (const auto& child : node->children) {
            searchBatchRecursive(child.get(), surviving, out);
        }
    }
    
    void searchBatchRecursive(const BloomNode* node,
                              const std::vector<uint64_t>& incoming_hashes,
                              std::vector<int>& out) const {
        std::vector<uint64_t> surviving;
        surviving.reserve(incoming_hashes.size());
        for (uint64_t h : incoming_hashes) {
            if (node->aggregate_filter->FindHash(h)) {
                surviving.push_back(h);
            }
        }
        if (surviving.empty()) {
            return;  // Entire subtree pruned for all M keys in the batch
        }

        if (node->is_leaf_parent) {
            for (int i = node->leaf_start; i < node->leaf_end; ++i) {
                for (uint64_t h : surviving) {
                    if (leaves_[i].filter->FindHash(h)) {
                        out.push_back(leaves_[i].row_group);
                        break;  // Deduplicated on the fly; leaves_ are ordered by row_group
                    }
                }
            }
            return;
        }

        for (const auto& child : node->children) {
            searchBatchRecursive(child.get(), surviving, out);
        }
    }

    /// Native call-stack recursion: shallow tree depth (<= 4 levels at BF=16)
    /// avoids explicit stack-allocation overhead without risking stack overflow.
    void searchRecursive(const BloomNode* node, uint64_t hash,
                         std::vector<int>& out) const {
        if (!node->aggregate_filter->FindHash(hash)) {
            return;  // Entire subtree pruned in O(1)
        }
        if (node->is_leaf_parent) {
            for (int i = node->leaf_start; i < node->leaf_end; ++i) {
                if (leaves_[i].filter->FindHash(hash)) {
                    out.push_back(leaves_[i].row_group);
                }
            }
            return;
        }
        for (const auto& child : node->children) {
            searchRecursive(child.get(), hash, out);
        }
    }

    /// Computes dst |= src using 64-bit word operations.
    static void bitwiseOrInPlace(std::vector<uint8_t>& dst,
                                 const std::vector<uint8_t>& src) {
        const size_t n_words = std::min(dst.size(), src.size()) / sizeof(uint64_t);
        auto* d64 = reinterpret_cast<uint64_t*>(dst.data());
        const auto* s64 = reinterpret_cast<const uint64_t*>(src.data());
        for (size_t i = 0; i < n_words; ++i) {
            d64[i] |= s64[i];
        }
    }

    static std::unique_ptr<parquet::BlockSplitBloomFilter> deserializeFilter(
        const std::vector<uint8_t>& bytes);
};
