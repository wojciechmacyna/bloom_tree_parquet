#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <parquet/properties.h>


#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>

/// Generates a 10M-row Parquet benchmark file with native BlockSplitBloomFilters.
/// Supports two physical key distributions:
///   - DISPERSED: each key appears in `target_rgs` evenly strided Row Groups.
///   - CLUSTERED: each key is localized within a contiguous block of `target_rgs`.
int main(int argc, char** argv) {
    const std::string out_file =
        (argc > 1) ? argv[1] : "test_10m_rg10000_trg500_DISPERSED_fpp0p0001.parquet";
    const int64_t num_rg = (argc > 2) ? std::stoll(argv[2]) : 10000;
    std::string layout = (argc > 3) ? argv[3] : "dispersed";
    const double fpp = (argc > 4) ? std::stod(argv[4]) : 0.0001;
    const int64_t target_rgs_per_user =
        (argc > 5) ? std::stoll(argv[5]) : std::max<int64_t>(1, (num_rg * 5) / 100);

    std::transform(layout.begin(), layout.end(), layout.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const bool clustered = (layout == "clustered");

    constexpr int64_t total_rows = 10'000'000;
    const int64_t rows_per_rg = total_rows / num_rg;
    const int64_t stride = std::max<int64_t>(1, num_rg / target_rgs_per_user);

    std::cout << "Generating " << out_file
              << " [layout=" << (clustered ? "CLUSTERED" : "DISPERSED")
              << ", RGs=" << num_rg
              << ", target_rgs=" << target_rgs_per_user
              << " (" << (100.0 * target_rgs_per_user / num_rg) << "%)"
              << ", fpp=" << fpp << "]...\n";

    auto schema = arrow::schema({
        arrow::field("id", arrow::int64()),
        arrow::field("username", arrow::utf8())
    });

    // Pre-allocate Arrow builders to avoid dynamic buffer reallocations
    arrow::Int64Builder id_builder;
    arrow::StringBuilder user_builder;
    if (!id_builder.Reserve(total_rows).ok() ||
        !user_builder.Reserve(total_rows).ok() ||
        !user_builder.ReserveData(total_rows * 12).ok()) {
        std::cerr << "ERROR: Failed to reserve Arrow builder memory\n";
        return 1;
    }

    int64_t row_id = 0;
    char buf[32];
    for (int64_t rg = 0; rg < num_rg; ++rg) {
        if (clustered) {
            // Contiguous layout: adjacent Row Groups share the same key cluster
            const int64_t cluster_id = rg / target_rgs_per_user;
            const int64_t base_user = cluster_id * rows_per_rg;
            for (int64_t j = 0; j < rows_per_rg; ++j) {
                id_builder.UnsafeAppend(row_id++);
                std::snprintf(buf, sizeof(buf), "user_%07lld",
                              static_cast<long long>(base_user + j));
                user_builder.UnsafeAppend(buf, 12);
            }
        } else {
            // Dispersed layout: identical key sets are strided across the file
            const int64_t bucket = rg % stride;
            for (int64_t j = 0; j < rows_per_rg; ++j) {
                id_builder.UnsafeAppend(row_id++);
                std::snprintf(buf, sizeof(buf), "user_%07lld",
                              static_cast<long long>(bucket + j * stride));
                user_builder.UnsafeAppend(buf, 12);
            }
        }
    }

    std::shared_ptr<arrow::Array> id_array;
    std::shared_ptr<arrow::Array> user_array;
    if (!id_builder.Finish(&id_array).ok() || !user_builder.Finish(&user_array).ok()) {
        std::cerr << "ERROR: Failed to finalize Arrow arrays\n";
        return 1;
    }

    auto table = arrow::Table::Make(schema, {id_array, user_array});

    // Disable dictionary encoding so Parquet relies strictly on Bloom filters for pruning
    parquet::BloomFilterOptions bf_opts;
    bf_opts.fpp = fpp;
    bf_opts.ndv = rows_per_rg;

    auto props = parquet::WriterProperties::Builder()
        .disable_dictionary("username")
        ->enable_bloom_filter("username", bf_opts)
        ->max_row_group_length(rows_per_rg)
        ->build();

    auto outfile_res = arrow::io::FileOutputStream::Open(out_file);
    if (!outfile_res.ok()) {
        std::cerr << "ERROR: " << outfile_res.status().ToString() << "\n";
        return 1;
    }

    auto writer_res = parquet::arrow::FileWriter::Open(
        *schema, arrow::default_memory_pool(), *outfile_res, props);
    if (!writer_res.ok()) {
        std::cerr << "ERROR: " << writer_res.status().ToString() << "\n";
        return 1;
    }

    auto writer = std::move(*writer_res);
    if (!writer->WriteTable(*table, rows_per_rg).ok() || !writer->Close().ok()) {
        std::cerr << "ERROR: Failed writing/closing Parquet file\n";
        return 1;
    }

    std::cout << "Done: " << out_file << "\n";
    return 0;
}
