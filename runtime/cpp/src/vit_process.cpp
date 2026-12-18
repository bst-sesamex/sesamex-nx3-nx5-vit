/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
#include "vit_process.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>

#include <opencv2/imgproc.hpp>

#include "bsnn_model_load.h"

namespace vit {

namespace {

// Same offset as Python int(round((extent - crop) / 2.0)) (round half to even),
// so C++ and the Python demo / evaluator crop identical pixels.
int center_offset(int extent, int crop) {
    const int lower = (extent - crop) / 2;
    return lower + (((extent - crop) % 2 != 0 && lower % 2 != 0) ? 1 : 0);
}

}  // namespace

bool preprocess(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, std::string& error) {
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        error = "expected a non-empty 8-bit 3-channel image";
        return false;
    }
    if (attr.dtype != BSNN_TENSOR_UINT8 || attr.dims_size < 3 ||
        attr.dims[0] != kInputSize || attr.dims[1] != kInputSize || attr.dims[2] != 3) {
        error = "model input is not UINT8 224x224x3";
        return false;
    }
    const int pitch = std::max<int>(static_cast<int>(attr.pitches[0]), kInputSize);

    const double scale = static_cast<double>(kResizeShort) / std::min(bgr.cols, bgr.rows);
    const int rw = std::max(kResizeShort, static_cast<int>(bgr.cols * scale));
    const int rh = std::max(kResizeShort, static_cast<int>(bgr.rows * scale));
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(rw, rh), 0.0, 0.0, cv::INTER_LINEAR);
    const cv::Mat crop = resized(cv::Rect(center_offset(rw, kInputSize),
                                          center_offset(rh, kInputSize),
                                          kInputSize, kInputSize));

    const size_t plane = static_cast<size_t>(kInputSize) * pitch;
    buf.assign(std::max(attr.size, 3 * plane), 0);
    for (int y = 0; y < kInputSize; ++y) {
        const cv::Vec3b* row = crop.ptr<cv::Vec3b>(y);
        for (int x = 0; x < kInputSize; ++x) {
            const size_t off = static_cast<size_t>(y) * pitch + x;
            buf[0 * plane + off] = row[x][2];  // R
            buf[1 * plane + off] = row[x][1];  // G
            buf[2 * plane + off] = row[x][0];  // B
        }
    }
    return true;
}

std::vector<Prediction> postprocess(const BSNN_MODEL& model, int top_k,
                                    std::string& error) {
    if (model.GetOutputs().empty() || model.GetOutputAttrs().empty() ||
        model.GetOutputs()[0] == nullptr || model.GetOutputs()[0]->va == nullptr) {
        error = "no output tensor";
        return {};
    }
    const bsnn_tensor_attr& attr = model.GetOutputAttrs()[0];
    if (attr.dtype != BSNN_TENSOR_INT8) {
        error = "expected INT8 logits";
        return {};
    }
    const float scale = BSNN_MODEL::QuantScale(attr, 0);
    const auto* raw = static_cast<const int8_t*>(model.GetOutputs()[0]->va);

    // Only the first 1000 elements are logits; the rest of the pitch is padding.
    std::vector<float> logits(kNumClasses);
    for (int i = 0; i < kNumClasses; ++i) logits[i] = raw[i] * scale;

    const float max_logit = *std::max_element(logits.begin(), logits.end());
    double denom = 0.0;
    for (float v : logits) denom += std::exp(static_cast<double>(v - max_logit));

    std::vector<int> idx(kNumClasses);
    std::iota(idx.begin(), idx.end(), 0);
    top_k = std::max(1, std::min(top_k, kNumClasses));
    // Quantized logits tie often; break ties by the larger class id so C++,
    // Python and the PC reference rank identically.
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a > b;
    });

    std::vector<Prediction> out;
    for (int i = 0; i < top_k; ++i) {
        const int c = idx[i];
        out.push_back({c, static_cast<float>(
            std::exp(static_cast<double>(logits[c] - max_logit)) / denom)});
    }
    return out;
}

std::vector<std::string> load_class_names(const std::string& path) {
    std::vector<std::string> names;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        std::string name = tab == std::string::npos ? line : line.substr(tab + 1);
        const auto comma = name.find(',');
        if (comma != std::string::npos) name = name.substr(0, comma);
        names.push_back(name);
    }
    if (names.size() != static_cast<size_t>(kNumClasses)) names.clear();
    return names;
}

cv::Mat draw_result(const cv::Mat& bgr, const Prediction& top1, const std::string& name) {
    cv::Mat out = bgr.clone();
    char text[256];
    std::snprintf(text, sizeof(text), "%s  %.1f%%", name.c_str(), top1.probability * 100.0f);
    const double font_scale = std::max(0.6, out.cols / 900.0);
    const int thickness = std::max(1, static_cast<int>(font_scale * 2));
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
    const int pad = static_cast<int>(8 * font_scale);
    cv::rectangle(out, cv::Rect(0, 0, ts.width + 2 * pad, ts.height + baseline + 2 * pad),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(out, text, cv::Point(pad, pad + ts.height), cv::FONT_HERSHEY_SIMPLEX,
                font_scale, cv::Scalar(0, 255, 255), thickness, cv::LINE_AA);
    return out;
}

}  // namespace vit
