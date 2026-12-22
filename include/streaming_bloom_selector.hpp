#pragma once

#include "bloom_tree_types.hpp"

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/bloom_filter.h>
#include <parquet/bloom_filter_reader.h>
#include <parquet/file_reader.h>
#include <parquet/metadata.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

/// Immutable point-in-time snapshot of the Warm and Cold index tiers,
/// shared lock-free with concurrent reader threads via std::shared_ptr.
struct IndexSnapshot {
    std::shared_ptr<const std::vector<std::shared_ptr<const Leaf>>> coldLeaves;
    std::shared_ptr<const std::vector<BloomTreeGroup>> coldTrees;
    std::vector<int> coldMissingRowGroups;

    std::vector<std::shared_ptr<const Leaf>> warmLeaves;
    std::vector<int> warmMissingRowGroups;
};

/// Two-tier (Warm-Cold) streaming candidate Row Group selector for Apache Parquet.
/// Combines linear scanning over recently closed Row Groups (Warm tier) with
/// hierarchical B-ary BloomTree pruning over compacted history (Cold tier),
/// using copy-on-write snapshots and a background builder thread for non-blocking reads.
class StreamingBloomSelector {
public:
    /// Initializes the hash prototype, publishes an empty initial snapshot,
    /// and starts the background Cold-tier builder thread.
    explicit StreamingBloomSelector(int branchingFactor = 16,
                                      size_t warmPromoteThreshold = 64)
        : branchingFactor_(branchingFactor),
          warmPromoteThreshold_(warmPromoteThreshold) {
        std::vector<uint8_t> dummy(32, 0);
        hashPrototype_.Init(dummy.data(), static_cast<uint32_t>(dummy.size()));

        auto initial = std::make_shared<IndexSnapshot>();
        initial->coldLeaves =
            std::make_shared<const std::vector<std::shared_ptr<const Leaf>>>();
        initial->coldTrees =
            std::make_shared<const std::vector<BloomTreeGroup>>();
        currentSnapshot_ = std::move(initial);

        worker_ = std::thread(&StreamingBloomSelector::backgroundBuilderLoop, this);
    }

    /// Signals the background builder thread to stop and waits for it to join.
    ~StreamingBloomSelector() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) {
            worker_.join();
        }
    }


    StreamingBloomSelector(const StreamingBloomSelector&) = delete;
    StreamingBloomSelector& operator=(const StreamingBloomSelector&) = delete;

    /// Resolves the physical column index in a Parquet schema by column name.
    static int resolveColumnIndex(const parquet::SchemaDescriptor* schema,
                                  const std::string& columnName) {
        if (!schema) {
            throw std::invalid_argument("Null Parquet schema descriptor");
        }
        const int colIdx = schema->ColumnIndex(columnName);
        if (colIdx < 0) {
            throw std::invalid_argument("Column not found in Parquet schema: " + columnName);
        }
        return colIdx;
    }

    /// Serializes a Parquet BloomFilter and extracts its raw bitset bytes
    /// (stripping the leading Thrift header).
    static bool extractBitset(parquet::BloomFilter* filter,
                              std::vector<uint8_t>& bitset,
                              uint32_t& bitsetSize) {
        if (!filter) {
            return false;
        }

        auto outputResult = arrow::io::BufferOutputStream::Create();
        if (!outputResult.ok()) {
            return false;
        }

        auto output = *outputResult;
        filter->WriteTo(output.get());

        auto bufferResult = output->Finish();
        if (!bufferResult.ok()) {
            return false;
        }

        auto buffer = *bufferResult;
        bitsetSize = filter->GetBitsetSize();
        if (buffer->size() < bitsetSize) {
            return false;
        }

        const int64_t offset = buffer->size() - bitsetSize;
        bitset.assign(buffer->data() + offset,
                      buffer->data() + buffer->size());
        return true;
    }

    /// Loads the column Bloom filter for a closed Row Group and constructs a Leaf node.
    /// Returns nullptr if the Row Group does not contain a Bloom filter for the column.
    static std::shared_ptr<const Leaf> extractLeafFromRowGroup(
        parquet::BloomFilterReader& bloomReader,
        int rowGroup,
        int columnIndex) {
        auto rgBloom = bloomReader.RowGroup(rowGroup);
        if (!rgBloom) {
            return nullptr;
        }

        auto filter = rgBloom->GetColumnBloomFilter(columnIndex);
        if (!filter) {
            return nullptr;
        }

        auto leaf = std::make_shared<Leaf>();
        leaf->rowGroup = rowGroup;
        leaf->nativeFilter = std::move(filter);

        if (!extractBitset(leaf->nativeFilter.get(), leaf->bits, leaf->bitsetSize)) {
            throw std::runtime_error("Failed to extract Bloom bitset for RG " +
                                     std::to_string(rowGroup));
        }

        return leaf;
    }

    /// Computes a 64-bit hash compatible with Parquet's BlockSplitBloomFilter.
    uint64_t computeHash(const std::string& value) const {
        return hashPrototype_.Hash(value);
    }

    /// Write-path hook invoked immediately after a Row Group is closed on disk.
    /// Appends the leaf to the Warm tier, publishes an updated snapshot, and wakes
    /// the background builder once the Warm promotion threshold is reached.
    void onRowGroupClosed(int rowGroup, std::shared_ptr<const Leaf> leaf) {
        bool shouldNotify = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (leaf) {
                pendingWarmLeaves_.push_back(std::move(leaf));
            } else {
                pendingWarmMissing_.push_back(rowGroup);
            }

            publishSnapshotLocked(currentSnapshot_->coldLeaves,
                                  currentSnapshot_->coldTrees,
                                  currentSnapshot_->coldMissingRowGroups);

            if (!buildingInProgress_ &&
                pendingWarmLeaves_.size() >= warmPromoteThreshold_) {
                shouldNotify = true;
            }
        }

        if (shouldNotify) {
            cv_.notify_one();
        }
    }

    /// Synchronously promotes all pending Warm Row Groups into the Cold BloomTree tier,
    /// waiting for any in-flight background rebuild to complete first.
    void flushWarmToColdSync() {
        std::vector<std::shared_ptr<const Leaf>> leavesToBuild;
        std::vector<int> missingToMerge;
        size_t promotedLeaves = 0;
        size_t promotedMissing = 0;

        {
            std::unique_lock<std::mutex> lock(mtx_);
            cvDone_.wait(lock, [this] { return !buildingInProgress_; });

            if (pendingWarmLeaves_.empty() && pendingWarmMissing_.empty()) {
                return;
            }

            buildingInProgress_ = true;
            promotedLeaves = pendingWarmLeaves_.size();
            promotedMissing = pendingWarmMissing_.size();

            leavesToBuild = allColdLeaves_;
            leavesToBuild.insert(leavesToBuild.end(),
                                 pendingWarmLeaves_.begin(),
                                 pendingWarmLeaves_.end());

            missingToMerge = allColdMissing_;
            missingToMerge.insert(missingToMerge.end(),
                                  pendingWarmMissing_.begin(),
                                  pendingWarmMissing_.end());
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto newTrees = std::make_shared<const std::vector<BloomTreeGroup>>(
            buildTrees(leavesToBuild, branchingFactor_));
        const auto t1 = std::chrono::steady_clock::now();
        const double buildUs =
            std::chrono::duration<double, std::micro>(t1 - t0).count();

        auto newColdLeaves =
            std::make_shared<const std::vector<std::shared_ptr<const Leaf>>>(
                std::move(leavesToBuild));

        {
            std::lock_guard<std::mutex> lock(mtx_);
            allColdLeaves_ = *newColdLeaves;
            allColdMissing_ = std::move(missingToMerge);

            pendingWarmLeaves_.erase(
                pendingWarmLeaves_.begin(),
                pendingWarmLeaves_.begin() + static_cast<ptrdiff_t>(promotedLeaves));
            pendingWarmMissing_.erase(
                pendingWarmMissing_.begin(),
                pendingWarmMissing_.begin() + static_cast<ptrdiff_t>(promotedMissing));

            publishSnapshotLocked(std::move(newColdLeaves),
                                  std::move(newTrees),
                                  allColdMissing_);
            ++rebuildCount_;
            lastRebuildUs_ = buildUs;
            buildingInProgress_ = false;
        }
        cvDone_.notify_all();
    }

    /// Read path (hot path): acquires the latest immutable IndexSnapshot and returns
    /// sorted candidate Row Group IDs across Cold, Warm, and unindexed Row Groups.
    std::vector<int> selectCandidates(uint64_t hash) const {
        std::shared_ptr<const IndexSnapshot> snap;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            snap = currentSnapshot_;
        }

        std::vector<int> candidates;
        candidates.reserve(snap->warmLeaves.size() +
                           snap->coldMissingRowGroups.size() +
                           snap->warmMissingRowGroups.size() + 16);

        // 1. Cold tier: recursive BloomTree pruning (default branching factor = 16)
        if (snap->coldTrees && snap->coldLeaves) {
            for (const auto& tree : *snap->coldTrees) {
                searchRecursive(tree.root.get(),
                                hash,
                                *snap->coldLeaves,
                                candidates);
            }
        }

        // 2. Warm tier: flat linear scan over recently closed Row Groups
        for (const auto& leaf : snap->warmLeaves) {
            if (leaf->nativeFilter->FindHash(hash)) {
                candidates.push_back(leaf->rowGroup);
            }
        }

        // 3. Row Groups without a Bloom filter (included unconditionally to guarantee zero false negatives)
        candidates.insert(candidates.end(),
                          snap->coldMissingRowGroups.begin(),
                          snap->coldMissingRowGroups.end());
        candidates.insert(candidates.end(),
                          snap->warmMissingRowGroups.begin(),
                          snap->warmMissingRowGroups.end());

        std::sort(candidates.begin(), candidates.end());
        return candidates;
    }


    /// Batch read path: acquires the latest immutable IndexSnapshot once and prunes
    /// Cold subtrees across all M hashes simultaneously before scanning Warm leaves.
    std::vector<int> selectCandidatesBatch(const std::vector<uint64_t>& hashes) const {
        if (hashes.empty()) {
            return {};
        }

        std::shared_ptr<const IndexSnapshot> snap;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            snap = currentSnapshot_;
        }

        std::vector<int> candidates;
        candidates.reserve(snap->warmLeaves.size() +
                           snap->coldMissingRowGroups.size() +
                           snap->warmMissingRowGroups.size() + hashes.size() * 2);

        // 1. Cold tier: amortized top-down batched BloomTree pruning
        if (snap->coldTrees && snap->coldLeaves) {
            for (const auto& tree : *snap->coldTrees) {
                searchBatchedRecursive(tree.root.get(),
                                       hashes,
                                       *snap->coldLeaves,
                                       candidates);
            }
        }

        // 2. Warm tier: flat linear scan over recently closed Row Groups (< 64)
        for (const auto& leaf : snap->warmLeaves) {
            for (uint64_t hash : hashes) {
                if (leaf->nativeFilter->FindHash(hash)) {
                    candidates.push_back(leaf->rowGroup);
                    break;
                }
            }
        }

        // 3. Row Groups without a Bloom filter (preserves zero false negatives)
        candidates.insert(candidates.end(),
                          snap->coldMissingRowGroups.begin(),
                          snap->coldMissingRowGroups.end());
        candidates.insert(candidates.end(),
                          snap->warmMissingRowGroups.begin(),
                          snap->warmMissingRowGroups.end());

        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        return candidates;
    }

    /// Computes a 64-bit hash compatible with Parquet's BlockSplitBloomFilter for int64 keys.
    uint64_t computeHashInt64(int64_t value) const {
        return hashPrototype_.Hash(value);
    }


    /// Returns the current number of leaves buffered in the Warm tier.
    size_t warmSize() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return pendingWarmLeaves_.size();
    }

    /// Returns the total number of leaves indexed in the Cold tier.
    size_t coldSize() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return allColdLeaves_.size();
    }

    /// Returns the cumulative number of Cold-tier BloomTree rebuilds.
    uint64_t rebuildCount() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return rebuildCount_;
    }

    /// Returns the duration (in microseconds) of the most recent Cold-tier tree build.
    double lastRebuildUs() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return lastRebuildUs_;
    }

private:
    /// Instantiates a native Parquet BlockSplitBloomFilter from a raw byte vector.
    static std::unique_ptr<parquet::BlockSplitBloomFilter> createFilter(
        const std::vector<uint8_t>& bits) {
        auto filter = std::make_unique<parquet::BlockSplitBloomFilter>();
        filter->Init(bits.data(), static_cast<uint32_t>(bits.size()));
        return filter;
    }

    /// Recursively traverses a BloomTree node with a batch of active hashes,
    /// filtering out non-matching keys at each level and pruning empty subtrees.
    static void searchBatchedRecursive(
        const Node* node,
        const std::vector<uint64_t>& activeHashes,
        const std::vector<std::shared_ptr<const Leaf>>& leaves,
        std::vector<int>& candidates) {
        if (!node || activeHashes.empty()) {
            return;
        }

        std::vector<uint64_t> surviving;
        surviving.reserve(activeHashes.size());
        for (uint64_t h : activeHashes) {
            if (node->filter->FindHash(h)) {
                surviving.push_back(h);
            }
        }

        if (surviving.empty()) {
            return;
        }

        if (node->isLeaf()) {
            candidates.push_back(leaves[node->leafIndex]->rowGroup);
            return;
        }

        for (const auto& child : node->children) {
            searchBatchedRecursive(child.get(), surviving, leaves, candidates);
        }
    }
    
    /// Recursively constructs a B-ary BloomTree node over leaves[indexes[begin..end)],
    /// aggregating child bitsets via bitwise OR at internal nodes.
    static std::unique_ptr<Node> buildNode(
        const std::vector<std::shared_ptr<const Leaf>>& leaves,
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
            node->filter = createFilter(leaves[index]->bits);
            return node;
        }

        const size_t count = end - begin;
        const size_t childCount =
            std::min(static_cast<size_t>(branchingFactor), count);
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

        const uint32_t bitsetSize = leaves[indexes[begin]]->bitsetSize;
        std::vector<uint8_t> aggregate(bitsetSize, 0);

        for (size_t i = begin; i < end; ++i) {
            const auto& bits = leaves[indexes[i]]->bits;
            for (uint32_t b = 0; b < bitsetSize; ++b) {
                aggregate[b] |= bits[b];
            }
        }

        node->filter = createFilter(aggregate);
        return node;
    }

    /// Partitions leaves by bitset byte size and builds one BloomTreeGroup per distinct size.
    static std::vector<BloomTreeGroup> buildTrees(
        const std::vector<std::shared_ptr<const Leaf>>& leaves,
        int branchingFactor) {
        std::map<uint32_t, std::vector<int>> groups;
        for (size_t i = 0; i < leaves.size(); ++i) {
            groups[leaves[i]->bitsetSize].push_back(static_cast<int>(i));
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

    /// Recursively traverses a BloomTree node, pruning entire subtrees on negative hash probes.
    static void searchRecursive(
        const Node* node,
        uint64_t hash,
        const std::vector<std::shared_ptr<const Leaf>>& leaves,
        std::vector<int>& candidates) {
        if (!node || !node->filter->FindHash(hash)) {
            return;
        }

        if (node->isLeaf()) {
            candidates.push_back(leaves[node->leafIndex]->rowGroup);
            return;
        }

        for (const auto& child : node->children) {
            searchRecursive(child.get(), hash, leaves, candidates);
        }
    }

    /// Publishes a new immutable IndexSnapshot; caller must hold mtx_.
    void publishSnapshotLocked(
        std::shared_ptr<const std::vector<std::shared_ptr<const Leaf>>> coldLeaves,
        std::shared_ptr<const std::vector<BloomTreeGroup>> coldTrees,
        const std::vector<int>& coldMissing) {
        auto next = std::make_shared<IndexSnapshot>();
        next->coldLeaves = std::move(coldLeaves);
        next->coldTrees = std::move(coldTrees);
        next->coldMissingRowGroups = coldMissing;
        next->warmLeaves = pendingWarmLeaves_;
        next->warmMissingRowGroups = pendingWarmMissing_;
        currentSnapshot_ = std::move(next);
    }

    /// Worker thread loop that asynchronously compacts Warm leaves into the Cold BloomTree
    /// outside the mutex lock before atomically publishing the updated snapshot.
    void backgroundBuilderLoop() {
        while (true) {
            std::vector<std::shared_ptr<const Leaf>> leavesToBuild;
            std::vector<int> missingToMerge;
            size_t promotedLeaves = 0;
            size_t promotedMissing = 0;

            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_.wait(lock, [this] {
                    return stop_ ||
                           (!buildingInProgress_ &&
                            pendingWarmLeaves_.size() >= warmPromoteThreshold_);
                });

                if (stop_) {
                    return;
                }

                buildingInProgress_ = true;
                promotedLeaves = pendingWarmLeaves_.size();
                promotedMissing = pendingWarmMissing_.size();

                leavesToBuild = allColdLeaves_;
                leavesToBuild.insert(leavesToBuild.end(),
                                     pendingWarmLeaves_.begin(),
                                     pendingWarmLeaves_.end());

                missingToMerge = allColdMissing_;
                missingToMerge.insert(missingToMerge.end(),
                                      pendingWarmMissing_.begin(),
                                      pendingWarmMissing_.end());
            }

            const auto t0 = std::chrono::steady_clock::now();
            auto newTrees = std::make_shared<const std::vector<BloomTreeGroup>>(
                buildTrees(leavesToBuild, branchingFactor_));
            const auto t1 = std::chrono::steady_clock::now();
            const double buildUs =
                std::chrono::duration<double, std::micro>(t1 - t0).count();

            auto newColdLeaves =
                std::make_shared<const std::vector<std::shared_ptr<const Leaf>>>(
                    std::move(leavesToBuild));

            {
                std::lock_guard<std::mutex> lock(mtx_);
                allColdLeaves_ = *newColdLeaves;
                allColdMissing_ = std::move(missingToMerge);

                pendingWarmLeaves_.erase(
                    pendingWarmLeaves_.begin(),
                    pendingWarmLeaves_.begin() + static_cast<ptrdiff_t>(promotedLeaves));
                pendingWarmMissing_.erase(
                    pendingWarmMissing_.begin(),
                    pendingWarmMissing_.begin() + static_cast<ptrdiff_t>(promotedMissing));

                publishSnapshotLocked(std::move(newColdLeaves),
                                      std::move(newTrees),
                                      allColdMissing_);
                ++rebuildCount_;
                lastRebuildUs_ = buildUs;
                buildingInProgress_ = false;
            }
            cvDone_.notify_all();
        }
    }

    const int branchingFactor_;
    const size_t warmPromoteThreshold_;
    parquet::BlockSplitBloomFilter hashPrototype_;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable cvDone_;
    std::thread worker_;
    bool stop_ = false;
    bool buildingInProgress_ = false;

    std::vector<std::shared_ptr<const Leaf>> allColdLeaves_;
    std::vector<int> allColdMissing_;
    std::vector<std::shared_ptr<const Leaf>> pendingWarmLeaves_;
    std::vector<int> pendingWarmMissing_;
    std::shared_ptr<const IndexSnapshot> currentSnapshot_;

    uint64_t rebuildCount_ = 0;
    double lastRebuildUs_ = 0.0;
};