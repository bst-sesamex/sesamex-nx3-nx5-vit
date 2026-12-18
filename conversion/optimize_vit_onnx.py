#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""Rewrite a ViT 16x16/stride-16 patch embedding as two exact 4x4 convolutions.

This is an ONNX graph/weight transformation. It does not train or approximate
the model. For an original convolution weight W[o, c, y, x], the replacement
is:

  Conv(4x4, stride=4, C -> C*16), fixed one-hot pixel extraction
  Conv(4x4, stride=4, C*16 -> O), rearranged original weights

The second convolution produces the original tensor name, so the remainder of
the graph is unchanged.

Optionally (enabled by default) the transformer MLP output projections
/blocks/blocks.<i>/mlp/fc2/MatMul with weight [3072, 768] are rewritten as two
equivalent MatMul nodes of weight [1536, 768] whose results are summed:

  MatMul(x[..., 0:1536], W[0:1536, :]) + MatMul(x[..., 1536:3072], W[1536:3072, :])

In general the reduction dimension is cut into --fc2-parts equal slices:

  Sum_i MatMul(x[..., i*K/N:(i+1)*K/N], W[i*K/N:(i+1)*K/N, :])

Every original weight element is used exactly once and nothing is
approximated; only the association order of the fp32 accumulation changes. The
last Add produces the original MatMul output name, so the remainder of the
graph is unchanged. The input is cut with a single Split node (pass
--fc2-input-op slice to use one Slice node per part instead).

Whatever the transformations do, the emitted graph is re-ordered so that every
node appears after the nodes that produce its inputs.
"""

import argparse
import heapq
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


FC2_MATMUL_PATTERN = re.compile(r"(?:^|/)blocks\.\d+/mlp/fc2/MatMul$")


def _attribute(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            value = helper.get_attribute_value(attr)
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            return value
    return default


def _initializer_map(graph):
    return {initializer.name: initializer for initializer in graph.initializer}


def _replace_initializer(graph, name, array):
    for index, initializer in enumerate(graph.initializer):
        if initializer.name == name:
            del graph.initializer[index]
            break
    graph.initializer.append(numpy_helper.from_array(array, name=name))


def _update_initializer_graph_input(graph, name, shape):
    """Handle older ONNX exports that also list initializers as graph inputs."""
    for value_info in graph.input:
        if value_info.name != name:
            continue
        dims = value_info.type.tensor_type.shape.dim
        del dims[:]
        for size in shape:
            dims.add().dim_value = int(size)


def _report_input_validity(model):
    """Tell the user when the model they handed us is already invalid.

    Some toolchains leave the node list out of order and still load the model
    (ONNX Runtime sorts on its own), so this surfaces that state instead of
    letting it look like a problem the rewrite introduced.
    """
    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        print(f"Note: the input model already fails onnx.checker: {exc}")


def _find_target_conv(graph, node_name):
    if node_name:
        matches = [node for node in graph.node if node.name == node_name]
    else:
        matches = [
            node
            for node in graph.node
            if node.op_type == "Conv"
            and list(_attribute(node, "kernel_shape", [])) == [16, 16]
            and list(_attribute(node, "strides", [1, 1])) == [16, 16]
        ]

    if len(matches) != 1:
        names = [node.name or "<unnamed>" for node in matches]
        raise RuntimeError(
            f"Expected exactly one target Conv, found {len(matches)}: {names}. "
            "Pass --node-name if auto-detection is ambiguous."
        )
    node = matches[0]
    if node.op_type != "Conv":
        raise RuntimeError(f"Target node {node.name!r} is {node.op_type}, not Conv")
    return node   

def _validate_original_conv(node, weight):
    kernel = list(_attribute(node, "kernel_shape", weight.shape[-2:]))
    strides = list(_attribute(node, "strides", [1, 1]))
    dilations = list(_attribute(node, "dilations", [1, 1]))
    pads = list(_attribute(node, "pads", [0, 0, 0, 0]))
    group = int(_attribute(node, "group", 1))
    auto_pad = _attribute(node, "auto_pad", "NOTSET")

    if weight.ndim != 4 or kernel != [16, 16] or list(weight.shape[-2:]) != [16, 16]:
        raise RuntimeError(
            f"Expected a 16x16 2-D convolution, got weight shape {weight.shape} "
            f"and kernel_shape {kernel}"
        )
    if strides != [16, 16]:
        raise RuntimeError(f"Expected strides [16, 16], got {strides}")
    if dilations != [1, 1] or pads != [0, 0, 0, 0] or group != 1:
        raise RuntimeError(
            "The exact rewrite currently requires dilation=1, padding=0, group=1; "
            f"got dilations={dilations}, pads={pads}, group={group}"
        )
    if auto_pad not in (None, "", "NOTSET"):
        raise RuntimeError(f"Expected auto_pad=NOTSET, got {auto_pad!r}")     

def _make_replacement_weights(weight):
    out_channels, in_channels, _, _ = weight.shape

    # Channel order is (input_channel, inner_y, inner_x).
    first = np.zeros((in_channels * 16, in_channels, 4, 4), dtype=weight.dtype)
    for channel in range(in_channels):
        for inner_y in range(4):
            for inner_x in range(4):
                output_channel = channel * 16 + inner_y * 4 + inner_x
                first[output_channel, channel, inner_y, inner_x] = 1

    second = weight.reshape(out_channels, in_channels, 4, 4, 4, 4)
    second = second.transpose(0, 1, 3, 5, 2, 4)
    second = np.ascontiguousarray(second.reshape(out_channels, in_channels * 16, 4, 4))

    # This inexpensive inverse check proves that the weight permutation is lossless.
    reconstructed = second.reshape(out_channels, in_channels, 4, 4, 4, 4)
    reconstructed = reconstructed.transpose(0, 1, 4, 2, 5, 3).reshape(weight.shape)
    if not np.array_equal(reconstructed, weight):
        raise AssertionError("Internal error: replacement weight mapping is not reversible")

    return first, second       

def _opset_version(model):
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    return 0


def _producer_names(graph, tensor_name):
    return [node.name or "<unnamed>" for node in graph.node if tensor_name in node.output]


def _graph_names(graph):
    """Every node name and tensor name already used in the graph."""
    names = {initializer.name for initializer in graph.initializer}
    names.update(value_info.name for value_info in graph.input)
    names.update(node.name for node in graph.node if node.name)
    names.update(name for node in graph.node for name in [*node.input, *node.output])
    return names


def _remove_initializer(graph, name):
    """Drop an initializer, plus a legacy graph input that repeats the same name."""
    for index, initializer in enumerate(graph.initializer):
        if initializer.name == name:
            del graph.initializer[index]
            break
    for index, value_info in enumerate(graph.input):
        if value_info.name == name:
            del graph.input[index]
            break


def _declared_shape(graph, tensor_name):
    """Best-effort static shape of a tensor, read from the graph's type information."""
    for value_info in [*graph.input, *graph.value_info, *graph.output]:
        if value_info.name != tensor_name:
            continue
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("shape"):
            return None
        sizes = [
            int(dim.dim_value) if dim.HasField("dim_value") and dim.dim_value > 0 else None
            for dim in tensor_type.shape.dim
        ]
        return sizes or None
    return None


def _toposort_graph(graph):
    """Order the nodes of one graph so every producer precedes its consumers.

    Some exporters (and some graph-rewriting toolchains) leave the node list out
    of order. ONNX Runtime sorts internally, but onnx.checker rejects such a
    model, so the graph is re-sorted here. Independent nodes keep their original
    relative order, which makes this a no-op for an already sorted graph.
    Returns True when the order had to change.
    """
    nodes = []
    for node in graph.node:
        clone = onnx.NodeProto()
        clone.CopyFrom(node)
        nodes.append(clone)

    changed = False
    if len(nodes) > 1:
        producer = {}
        for index, node in enumerate(nodes):
            for name in node.output:
                if name:
                    producer[name] = index

        dependencies = [[] for _ in nodes]
        dependents = [[] for _ in nodes]
        for index, node in enumerate(nodes):
            for name in node.input:
                source = producer.get(name)
                if source is None or source == index or source in dependencies[index]:
                    continue
                dependencies[index].append(source)
                dependents[source].append(index)

        waiting = [len(item) for item in dependencies]
        ready = [index for index, count in enumerate(waiting) if not count]
        heapq.heapify(ready)
        ordered = []
        while ready:
            index = heapq.heappop(ready)
            ordered.append(nodes[index])
            for dependent in dependents[index]:
                waiting[dependent] -= 1
                if not waiting[dependent]:
                    heapq.heappush(ready, dependent)

        if len(ordered) != len(nodes):
            raise RuntimeError("Graph node dependencies contain a cycle and cannot be sorted")

        changed = any(reordered is not original for reordered, original in zip(ordered, nodes))
        del graph.node[:]
        graph.node.extend(ordered)

    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                changed = _toposort_graph(attribute.g) or changed
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attribute.graphs:
                    changed = _toposort_graph(subgraph) or changed
    return changed


def _find_fc2_matmuls(graph, requested_names):
    if requested_names:
        nodes = []
        for name in requested_names:
            matches = [node for node in graph.node if node.name == name]
            if len(matches) != 1:
                raise RuntimeError(f"Expected exactly one node named {name!r}, found {len(matches)}")
            nodes.append(matches[0])
    else:
        nodes = [
            node
            for node in graph.node
            if node.op_type == "MatMul" and FC2_MATMUL_PATTERN.search(node.name)
        ]

    # Detach the targets from the graph: mutating a protobuf repeated field
    # invalidates every element wrapper previously obtained from it.
    detached = []
    for node in nodes:
        if node.op_type != "MatMul":
            raise RuntimeError(f"fc2 target node {node.name!r} is {node.op_type}, not MatMul")
        clone = onnx.NodeProto()
        clone.CopyFrom(node)
        detached.append(clone)
    return detached


def _split_fc2_matmul(model, graph, node, parts, existing_names, input_op="split"):
    """Build the nodes and initializers that replace one fc2 MatMul.

    Nothing is committed here: the caller owns the graph, so a failure part way
    through leaves the model untouched. Returns (nodes, initializers, info).
    """
    if len(node.input) != 2 or len(node.output) != 1:
        raise RuntimeError(
            f"fc2 MatMul {node.name!r} must have two inputs and one output, "
            f"got inputs={list(node.input)}, outputs={list(node.output)}"
        )
    if parts < 2:
        raise RuntimeError(f"--fc2-parts must be at least 2, got {parts}")
    if input_op not in ("slice", "split"):
        raise RuntimeError(f"Unsupported fc2 input op {input_op!r}")

    data_name, weight_name = node.input
    initializers = _initializer_map(graph)
    if weight_name not in initializers:
        raise RuntimeError(
            f"fc2 weight {weight_name!r} is not an ONNX initializer "
            f"(produced by {_producer_names(graph, weight_name)}); "
            "only constant weights can be split"
        )

    weight = numpy_helper.to_array(initializers[weight_name])
    if weight.ndim != 2:
        raise RuntimeError(f"fc2 weight {weight_name!r} must be 2-D, got shape {weight.shape}")

    reduction, features = weight.shape
    if reduction % parts:
        raise RuntimeError(
            f"fc2 weight {weight_name!r} reduces over {reduction} values, which {parts} parts "
            "cannot split evenly; the weight may be stored transposed"
        )

    # MatMul contracts over the last axis of its first input, so a mismatch means
    # the initializer is not laid out the way this rewrite assumes.
    data_shape = _declared_shape(graph, data_name)
    if data_shape and data_shape[-1] is not None and data_shape[-1] != reduction:
        raise RuntimeError(
            f"fc2 MatMul {node.name!r} contracts {data_name!r} over axis -1 with size "
            f"{data_shape[-1]}, but weight {weight_name!r} expects {reduction}; "
            "refusing to split along the wrong axis"
        )

    opset = _opset_version(model)
    if input_op == "slice" and opset < 10:
        raise RuntimeError(f"The Slice based fc2 split requires opset >= 10, found {opset}")

    # Negative axes only exist from opset 11 on, otherwise address the real rank.
    axis = -1
    if opset < 11:
        if not data_shape:
            raise RuntimeError(
                f"Splitting {node.name!r} needs opset >= 11 or a declared rank for {data_name!r}"
            )
        axis = len(data_shape) - 1

    output_name = node.output[0]
    base_name = node.name or output_name
    split_size = reduction // parts
    split_tag = node.name.rsplit("/", 2)[-2] if "/" in node.name else "fc2"

    def unique(name):
        if name in existing_names:
            raise RuntimeError(f"Generated ONNX name already exists: {name}")
        existing_names.add(name)
        return name

    new_nodes = []
    new_initializers = []

    if input_op == "split":
        sizes_name = unique(f"{base_name}_input_split_sizes")
        data_parts = [
            unique(f"{data_name}_{split_tag}_split_{index}") for index in range(parts)
        ]
        new_initializers.append(
            numpy_helper.from_array(np.full((parts,), split_size, dtype=np.int64), name=sizes_name)
        )
        if opset >= 13:
            new_nodes.append(
                helper.make_node(
                    "Split",
                    [data_name, sizes_name],
                    data_parts,
                    name=unique(f"{base_name}_input_split"),
                    axis=axis,
                )
            )
        else:
            new_nodes.append(
                helper.make_node(
                    "Split",
                    [data_name],
                    data_parts,
                    name=unique(f"{base_name}_input_split"),
                    axis=axis,
                    split=[split_size] * parts,
                )
            )
    else:
        data_parts = []
        for index in range(parts):
            part_name = unique(f"{data_name}_{split_tag}_split_{index}")
            starts_name = unique(f"{base_name}_input_slice_{index}_starts")
            ends_name = unique(f"{base_name}_input_slice_{index}_ends")
            axes_name = unique(f"{base_name}_input_slice_{index}_axes")
            new_initializers.extend(
                [
                    numpy_helper.from_array(
                        np.array([index * split_size], dtype=np.int64), name=starts_name
                    ),
                    numpy_helper.from_array(
                        np.array([(index + 1) * split_size], dtype=np.int64), name=ends_name
                    ),
                    numpy_helper.from_array(np.array([axis], dtype=np.int64), name=axes_name),
                ]
            )
            new_nodes.append(
                helper.make_node(
                    "Slice",
                    [data_name, starts_name, ends_name, axes_name],
                    [part_name],
                    name=unique(f"{base_name}_input_slice_{index}"),
                )
            )
            data_parts.append(part_name)

    partial_names = []
    for index in range(parts):
        weight_part_name = unique(f"{weight_name}_split_{index}")
        partial_name = unique(f"{output_name}_split_{index}")
        new_initializers.append(
            numpy_helper.from_array(
                np.ascontiguousarray(weight[index * split_size:(index + 1) * split_size]),
                name=weight_part_name,
            )
        )
        new_nodes.append(
            helper.make_node(
                "MatMul",
                [data_parts[index], weight_part_name],
                [partial_name],
                name=unique(f"{base_name}_split_{index}"),
            )
        )
        partial_names.append(partial_name)

    accumulated = partial_names[0]
    for index in range(1, parts):
        final = index == parts - 1
        target = output_name if final else unique(f"{output_name}_partial_sum_{index}")
        new_nodes.append(
            helper.make_node(
                "Add",
                [accumulated, partial_names[index]],
                [target],
                name=unique(f"{base_name}_partial_sum_{index}"),
            )
        )
        accumulated = target

    return new_nodes, new_initializers, {
        "node": base_name,
        "weight": tuple(int(size) for size in weight.shape),
        "parts": parts,
        "slice": (split_size, int(features)),
    }


def split_fc2_matmuls(model, graph, requested_names, parts, input_op="split"):
    target_nodes = _find_fc2_matmuls(graph, requested_names)
    if not target_nodes:
        print("No /blocks/blocks.<i>/mlp/fc2/MatMul nodes found; fc2 split skipped")
        return []

    initializer_by_name = _initializer_map(graph)
    consumers = {}
    for node in graph.node:
        for name in node.input:
            if name in initializer_by_name:
                consumers.setdefault(name, []).append(node.name)

    existing_names = _graph_names(graph)

    replacements = {}
    split_initializers = []
    replaced_weights = []
    infos = []
    for node in target_nodes:
        weight_name = node.input[1]
        weight_consumers = consumers.get(weight_name, [])
        if weight_consumers != [node.name]:
            raise RuntimeError(
                f"Weight {weight_name!r} of fc2 MatMul {node.name!r} is consumed by "
                f"{weight_consumers}; refusing to replace a shared initializer"
            )
        new_nodes, new_initializers, info = _split_fc2_matmul(
            model, graph, node, parts, existing_names, input_op
        )
        replacements[node.name] = new_nodes
        split_initializers.extend(new_initializers)
        replaced_weights.append(weight_name)
        infos.append(info)

    # Replace the targets by walking the node list and re-reading each element:
    # every mutation of a protobuf repeated field invalidates the other wrappers.
    index = 0
    while index < len(graph.node):
        replacement = replacements.get(graph.node[index].name)
        if replacement is None:
            index += 1
            continue
        del graph.node[index]
        for offset, new_node in enumerate(replacement):
            graph.node.insert(index + offset, new_node)
        index += len(replacement)

    for weight_name in replaced_weights:
        _remove_initializer(graph, weight_name)
    graph.initializer.extend(split_initializers)

    return infos


def rewrite(
    input_path,
    output_path,
    node_name,
    fc2_nodes=None,
    fc2_parts=2,
    split_fc2=True,
    fc2_input_op="split",
):
    model = onnx.load(str(input_path))
    _report_input_validity(model)
    graph = model.graph
    initializers = _initializer_map(graph)
    target = _find_target_conv(graph, node_name)
    # Capture everything needed later: the node wrapper is invalidated as soon
    # as the node list is mutated.
    target_name = target.name

    if len(target.input) < 2 or target.input[1] not in initializers:
        raise RuntimeError(
            f"Target Conv weight {target.input[1] if len(target.input) > 1 else None!r} "
            "is not an ONNX initializer"
        )

    weight_name = target.input[1]
    weight = numpy_helper.to_array(initializers[weight_name])
    _validate_original_conv(target, weight)
    first_weight, second_weight = _make_replacement_weights(weight)

    first_weight_name = f"{weight_name}.patchify4"
    intermediate_name = f"{target.output[0]}.patchify4"
    first_node_name = f"{target_name or 'patch_embed_conv'}.patchify4"

    existing_names = {item.name for item in graph.initializer}
    existing_names.update(output for node in graph.node for output in node.output)
    for name in (first_weight_name, intermediate_name):
        if name in existing_names:
            raise RuntimeError(f"Generated ONNX name already exists: {name}")

    first_node = helper.make_node(
        "Conv",
        inputs=[target.input[0], first_weight_name],
        outputs=[intermediate_name],
        name=first_node_name,
        kernel_shape=[4, 4],
        strides=[4, 4],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )
    second_node = helper.make_node(
        "Conv",
        inputs=[intermediate_name, weight_name, *list(target.input[2:])],
        outputs=list(target.output),
        name=target.name,
        kernel_shape=[4, 4],
        strides=[4, 4],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )
    target_index = list(graph.node).index(target)
    del graph.node[target_index]
    graph.node.insert(target_index, first_node)
    graph.node.insert(target_index + 1, second_node)

    graph.initializer.append(numpy_helper.from_array(first_weight, name=first_weight_name))
    _replace_initializer(graph, weight_name, second_weight)
    _update_initializer_graph_input(graph, weight_name, second_weight.shape)

    split_infos = []
    if split_fc2:
        split_infos = split_fc2_matmuls(model, graph, fc2_nodes, fc2_parts, fc2_input_op)

    if _toposort_graph(graph):
        print("Note: input node order was not topological; the output has been sorted")

    onnx.checker.check_model(model, full_check=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))

    print(f"Replaced node: {target_name}")
    print(f"Original weight: {tuple(weight.shape)}")
    print(f"First Conv weight: {tuple(first_weight.shape)}, kernel=4, stride=4, bias=no")
    print(f"Second Conv weight: {tuple(second_weight.shape)}, kernel=4, stride=4")
    for info in split_infos:
        print(
            f"Split fc2 MatMul {info['node']}: {info['weight']} -> "
            f"{info['parts']} x {info['slice']}"
        )
    print(f"Saved: {output_path}")

def compare_with_onnxruntime(original_path, rewritten_path, seed):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("--compare requires onnxruntime") from exc

    # Load/run the two large ViT models sequentially to keep peak memory lower.
    original_session = ort.InferenceSession(str(original_path), providers=["CPUExecutionProvider"])
    original_inputs = original_session.get_inputs()
    if len(original_inputs) != 1:
        raise RuntimeError("Automatic comparison currently supports models with exactly one runtime input")

    original_input = original_inputs[0]
    if not all(isinstance(size, int) and size > 0 for size in original_input.shape):
        raise RuntimeError(f"--compare requires a static input shape, got {original_input.shape}")

    rng = np.random.default_rng(seed)
    data = rng.standard_normal(original_input.shape).astype(np.float32)
    original_outputs = original_session.run(None, {original_input.name: data})
    original_input_name = original_input.name
    original_input_shape = original_input.shape
    del original_session

    rewritten_session = ort.InferenceSession(str(rewritten_path), providers=["CPUExecutionProvider"])
    rewritten_inputs = rewritten_session.get_inputs()
    if len(rewritten_inputs) != 1:
        raise RuntimeError("Automatic comparison currently supports models with exactly one runtime input")
    rewritten_input = rewritten_inputs[0]
    if rewritten_input.name != original_input_name or rewritten_input.shape != original_input_shape:
        raise RuntimeError("Original and rewritten model inputs do not match")
    rewritten_outputs = rewritten_session.run(None, {rewritten_input.name: data})
    if len(original_outputs) != len(rewritten_outputs):
        raise RuntimeError("Original and rewritten model output counts do not match")

    for index, (expected, actual) in enumerate(zip(original_outputs, rewritten_outputs)):
        difference = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
        max_abs = float(difference.max(initial=0.0))
        mean_abs = float(difference.mean())
        cosine = float(
            np.dot(expected.ravel(), actual.ravel())
            / (np.linalg.norm(expected.ravel()) * np.linalg.norm(actual.ravel()) + 1e-30)
        )
        print(
            f"Output {index}: max_abs={max_abs:.8g}, mean_abs={mean_abs:.8g}, "
            f"cosine={cosine:.10f}"
        )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Original ONNX model")
    parser.add_argument("--output", type=Path, help="Rewritten ONNX model")
    parser.add_argument(
        "--node-name",
        default="/patch_embed/proj/Conv",
        help="Target Conv node name; pass an empty string to auto-detect",
    )
    parser.add_argument(
        "--fc2-nodes",
        default=None,
        help=(
            "Comma-separated MatMul node names to split along their reduction dimension. "
            "Defaults to every /blocks/blocks.<i>/mlp/fc2/MatMul node"
        ),
    )
    parser.add_argument(
        "--fc2-parts",
        type=int,
        default=2,
        help=(
            "Number of equal MatMul parts used for the fc2 split "
            "(default: 2, i.e. 3072 -> 1536 + 1536)"
        ),
    )
    parser.add_argument(
        "--no-split-fc2",
        action="store_true",
        help="Leave the fc2 MatMul nodes unchanged",
    )
    parser.add_argument(
        "--fc2-input-op",
        choices=("slice", "split"),
        default="split",
        help=(
            "How to cut the fc2 input into its parts: a single multi-output Split node, "
            "or one Slice node per part (default: split)"
        ),
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare full-model outputs using ONNX Runtime after rewriting",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for --compare")
    args = parser.parse_args()

    fc2_nodes = None
    if args.fc2_nodes:
        fc2_nodes = [name.strip() for name in args.fc2_nodes.split(",") if name.strip()]

    rewrite(
        args.input,
        args.output,
        args.node_name,
        fc2_nodes=fc2_nodes,
        fc2_parts=args.fc2_parts,
        split_fc2=not args.no_split_fc2,
        fc2_input_op=args.fc2_input_op,
    )
    if args.compare:
        compare_with_onnxruntime(args.input, args.output, args.seed)


if __name__ == "__main__":
    main()



