/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
#ifndef VIT_PROCESS_H
#define VIT_PROCESS_H

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "bsnn.h"

class BSNN_MODEL;

namespace vit {

constexpr int kInputSize = 224;     // model input W = H
constexpr int kResizeShort = 248;   // timm eval recipe: 224 / crop_pct(0.9)
constexpr int kNumClasses = 1000;   // ImageNet-1k

struct Prediction {
    int class_id;
    float probability;
};

// OpenCV BGR image -> model input buffer.
//   short edge -> 248 (INTER_LINEAR), center crop 224x224,
//   RGB planar UINT8 with the row pitch reported by the model (WHD = CHW).
// The model is compiled with source/target_image_format RGB and does the
// (x - 128) / 128 normalization internally.
bool preprocess(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, std::string& error);

// Dequantize the INT8 logits (scale queried from BSNN) and return Top-K.
std::vector<Prediction> postprocess(const BSNN_MODEL& model, int top_k,
                                    std::string& error);

// datasets/imagenet/imagenet_classes.txt: "<synset>\t<name, ...>" per line.
// Returns the first name of each class, or an empty vector if unreadable.
std::vector<std::string> load_class_names(const std::string& path);

// Draw the Top-1 label and confidence on a copy of the image.
cv::Mat draw_result(const cv::Mat& bgr, const Prediction& top1,
                    const std::string& name);

}  // namespace vit

#endif
