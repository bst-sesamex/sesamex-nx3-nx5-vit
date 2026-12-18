/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
// ViT-B/16 ImageNet-1k classification on BSNN (bsnnrt 0.13.0).
//
// Note: libbsnnrt 0.13.0 exports its own (GCC 8) std::filesystem symbols, which
// break std::filesystem in binaries built with GCC 11. Keep this runner free of
// <filesystem>; it only needs plain string paths.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "benchmark_timing.h"
#include "bsnn_model_load.h"
#include "vit_process.h"

namespace {

void usage(const char* prog) {
    std::printf("Usage: %s -i IMAGE -m MODEL_DIR [-l CLASSES_TXT] [-o OUT_IMAGE] [-k TOPK]"
                " [--engine auto|top|lite]\n", prog);
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string image_path = "./input.jpg";
    std::string model_dir = "./model";
    std::string labels_path;
    std::string out_path;
    int top_k = 5;
    const char* engine_cli = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &engine_cli)) continue;
        const bool has_val = i + 1 < argc;
        if (!std::strcmp(argv[i], "-i") && has_val) image_path = argv[++i];
        else if (!std::strcmp(argv[i], "-m") && has_val) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "-l") && has_val) labels_path = argv[++i];
        else if (!std::strcmp(argv[i], "-o") && has_val) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "-k") && has_val) top_k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        }
    }
    std::printf("-> Input image: %s\n-> Model dir:   %s\n", image_path.c_str(), model_dir.c_str());

    const cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Error: failed to read image: " << image_path << '\n';
        return 1;
    }

    BSNN_MODEL model(model_dir, 1, bst_bsnn::resolve_target_engine(engine_cli));
    if (!model.model_init_succ_ || model.GetInputAttrs().empty()) {
        std::cerr << "Error: model initialization failed\n";
        return 1;
    }

    std::string error;
    std::vector<uint8_t> input;
    const auto t_pre = std::chrono::steady_clock::now();
    if (!vit::preprocess(img, model.GetInputAttrs()[0], input, error)) {
        std::cerr << "Error: preprocess: " << error << '\n';
        return 1;
    }
    const double pre_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_pre).count();

    // Run() warms up once, then times one synchronous bsnn_run + bsnn_wait.
    if (!model.Run(input.data(), input.size())) {
        std::cerr << "Error: inference failed\n";
        return 1;
    }
    std::printf("-> Preprocess time: %.3f ms\n", pre_ms);
    bst_benchmark::print_engine_inference_stats(model.engine_label(), model.LastInferUs());

    const auto preds = vit::postprocess(model, top_k, error);
    if (preds.empty()) {
        std::cerr << "Error: postprocess: " << error << '\n';
        return 1;
    }
    const auto names = labels_path.empty() ? std::vector<std::string>{}
                                           : vit::load_class_names(labels_path);
    auto name_of = [&](int id) {
        return names.empty() ? "class " + std::to_string(id) : names[static_cast<size_t>(id)];
    };

    std::printf("-> Top-%zu predictions:\n", preds.size());
    for (size_t i = 0; i < preds.size(); ++i) {
        std::printf("   %zu. [%3d] %-28s %.4f\n", i + 1, preds[i].class_id,
                    name_of(preds[i].class_id).c_str(), preds[i].probability);
    }

    if (!out_path.empty()) {
        if (cv::imwrite(out_path, vit::draw_result(img, preds[0], name_of(preds[0].class_id)))) {
            std::printf("-> Saved: %s\n", out_path.c_str());
        } else {
            std::cerr << "Warning: failed to write " << out_path << '\n';
        }
    }
    std::printf("SUCCESS\n");
    return 0;
}
