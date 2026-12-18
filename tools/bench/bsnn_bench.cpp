// Copyright (c) 2026, Black Sesame Technologies Inc.
//
// SPDX-License-Identifier: MIT

// bsnn_bench: NPU latency and stability benchmark for one compiled model package.
//
// Loads <model_dir> with libbsnnrt, fills every input with random bytes, runs one warm-up
// inference, then
//   * latency: R rounds x N synchronous inferences; per-round mean of bsnn_run + bsnn_wait
//     (host<->device copies and pre/post-processing excluded); reports the median round;
//   * stability: back-to-back inferences for S seconds; reports frames and failures.
//
// Usage: bsnn_bench <model_dir> [--loops N] [--rounds R] [--stress-sec S]
// Output (one key=value line each): LOAD_OK, IO_BYTES, INTERNAL_BYTES, WEIGHT_BYTES, MEM_BYTES,
// ROUND_MS, MEDIAN_MS, FPS, STRESS_FRAMES,
// STRESS_FAIL, STRESS_SEC.

#include "bsnn_model_load.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/stat.h>

int main(int argc, char** argv) {
    if (argc < 2 || !std::strcmp(argv[1], "-h") || !std::strcmp(argv[1], "--help")) {
        std::printf("usage: %s <model_dir> [--loops N] [--rounds R] [--stress-sec S]\n", argv[0]);
        return argc < 2 ? 2 : 0;
    }
    const std::string model_dir = argv[1];
    int loops = 50, rounds = 3;
    double stress_sec = 5.0;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--loops")) loops = std::max(1, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--rounds")) rounds = std::max(1, std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--stress-sec")) stress_sec = std::atof(argv[i + 1]);
    }

    BSNN_MODEL model(model_dir, 1, bst_bsnn::resolve_target_engine(nullptr));
    if (!model.model_init_succ_) {
        std::printf("LOAD_OK=0\n");
        return 1;
    }
    std::mt19937 rng(0);
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<uint8_t*> ptrs;
    std::vector<size_t> sizes;
    uint64_t alloc = 0;
    for (const auto& a : model.GetInputAttrs()) {
        bufs.emplace_back(a.size);
        for (auto& b : bufs.back()) b = static_cast<uint8_t>(rng());
        ptrs.push_back(bufs.back().data());
        sizes.push_back(a.size);
        alloc += a.size;
    }
    for (const auto& a : model.GetOutputAttrs()) alloc += a.size;
    uint64_t internal = 0;
    if (bsnn_query(model.ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal, sizeof(uint64_t)) != BSNN_SUCCESS) {
        internal = 0;
    }
    struct stat st {};
    const uint64_t weights = stat((model_dir + "/weights.bin").c_str(), &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
    std::printf("LOAD_OK=1\nINPUTS=%zu\nOUTPUTS=%zu\nIO_BYTES=%llu\nINTERNAL_BYTES=%llu\nWEIGHT_BYTES=%llu\nMEM_BYTES=%llu\n",
                ptrs.size(), model.GetOutputAttrs().size(), static_cast<unsigned long long>(alloc),
                static_cast<unsigned long long>(internal), static_cast<unsigned long long>(weights),
                static_cast<unsigned long long>(alloc + internal + weights));

    std::vector<double> round_ms;
    for (int r = 0; r < rounds; ++r) {
        double sum_us = 0.0;
        for (int i = 0; i < loops; ++i) {
            if (!model.Run(ptrs, sizes)) {
                std::printf("RUN_FAIL round=%d iter=%d\n", r, i);
                return 1;
            }
            sum_us += static_cast<double>(model.LastInferUs());
        }
        round_ms.push_back(sum_us / loops / 1000.0);
    }
    std::vector<double> sorted = round_ms;
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[sorted.size() / 2];
    std::printf("ROUND_MS=");
    for (size_t i = 0; i < round_ms.size(); ++i) std::printf("%s%.3f", i ? "," : "", round_ms[i]);
    std::printf("\nMEDIAN_MS=%.3f\nFPS=%.2f\n", med, med > 0 ? 1000.0 / med : 0.0);

    long frames = 0, fails = 0;
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    while (stress_sec > 0 && elapsed < stress_sec) {
        if (model.Run(ptrs, sizes)) ++frames; else ++fails;
        if (fails > 0) break;
        elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    std::printf("STRESS_FRAMES=%ld\nSTRESS_FAIL=%ld\nSTRESS_SEC=%.2f\n", frames, fails, elapsed);
    return fails ? 1 : 0;
}
