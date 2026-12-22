#pragma once

#include <parquet/bloom_filter.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct Leaf {
    int rowGroup = -1;
    uint32_t bitsetSize = 0;
    std::vector<uint8_t> bits;
    std::unique_ptr<parquet::BloomFilter> nativeFilter;
};

struct Node {
    std::unique_ptr<parquet::BlockSplitBloomFilter> filter;
    std::vector<std::unique_ptr<Node>> children;
    int leafIndex = -1;

    bool isLeaf() const {
        return leafIndex >= 0;
    }
};

struct BloomTreeGroup {
    uint32_t bitsetSize = 0;
    std::unique_ptr<Node> root;
};

struct Query {
    std::string value;
    std::string category;
};

struct PreparedQuery {
    uint64_t hash = 0;
    std::string category;
    std::string value;
};

struct LevelMeasurement {
    uint64_t visited = 0;
    uint64_t positive = 0;
    uint64_t childrenScheduled = 0;

    double findHashNs = 0.0;
    double traversalNs = 0.0;
};

struct Measurement {
    double flatFindHashNs = 0.0;
    double internalFindHashNs = 0.0;
    double leafFindHashNs = 0.0;
    double sortNs = 0.0;

    uint64_t internalChecks = 0;
    uint64_t leafChecks = 0;
    uint64_t candidates = 0;

    uint64_t internalPositive = 0;
    uint64_t leafPositive = 0;

    uint64_t internalBytesChecked = 0;
    uint64_t leafBytesChecked = 0;

    double traversalNs = 0.0;
    std::vector<LevelMeasurement> levels;
};

struct VariantResult {
    std::string name;
    double medianUs = 0.0;
    double q1Us = 0.0;
    double q3Us = 0.0;
    Measurement instrumentation;
};

struct BenchmarkResult {
    std::vector<VariantResult> variants;
    bool correct = true;
};

struct E2ERoundResult {
    double selectionUs = 0.0;
    double readUs = 0.0;
    double verificationUs = 0.0;
    double totalUs = 0.0;

    uint64_t candidateRowGroups = 0;
    uint64_t actualMatches = 0;

    std::vector<uint64_t> matchesPerQuery;
};

struct TreeStatistics {
    double buildTimeUs = 0.0;
    uint64_t nodes = 0;
    uint64_t memoryBytes = 0;
};
