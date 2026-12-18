# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
""" ViT ONNX export script

Exports a timm model to ONNX with a fully static graph

The two attention forwards below are adapted from timm
(https://github.com/huggingface/pytorch-image-models, Apache-2.0): only the
fused-QKV split is rewritten so no intermediate tensor exceeds 4 dims.

Usage:
    python export_onnx_vit.py -o vit.onnx --model vit_base_patch16_224.augreg2_in21k_ft_in1k --device cpu
    python export_onnx_vit.py -o vit.onnx --model local-dir:/path/to/vit_base_patch16_224.augreg2_in21k_ft_in1k
"""
import argparse
import contextlib
import sys

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn.functional as F

import timm
from timm.layers.attention import Attention, AttentionRope, maybe_add_mask, resolve_self_attn_mask
from timm.layers.pos_embed_sincos import apply_rot_embed_cat
from timm.utils.model import reparameterize_model
from pathlib import Path

GREEN = '\033[1;32m'
RESET = '\033[0m'

parser = argparse.ArgumentParser(description='Export timm model to ONNX with static shapes')
parser.add_argument('--output', '-o', metavar='ONNX_FILE', help='path to output onnx model')
parser.add_argument('--model', '-m', metavar='MODEL', default='vit_base_patch16_224', help='model architecture (default vit_base_patch16_224)')
parser.add_argument('--checkpoint', default='', type=str, metavar='PATH', help='path to checkpoint (default: none, load pretrained weights online)')
parser.add_argument('--num-classes', type=int, default=None, help='Number classes in dataset')
parser.add_argument('--img-size', default=None, type=int, metavar='N', help='Input image dimension, uses model default if empty')
parser.add_argument('--input-size', default=None, nargs=3, type=int, metavar='N', help='Input all image dimensions (d h w), uses model default if empty')
parser.add_argument('--opset', type=int, default=17, help='ONNX opset to use (default: 17)')
parser.add_argument('--reparam', default=False, action='store_true', help='Reparameterize model')
parser.add_argument('--atol', type=float, default=1e-5, help='max allowed abs diff')
parser.add_argument('--rtol', type=float, default=1e-5, help='max allowed relative diff')
parser.add_argument('--verbose', default=False, action='store_true', help='Extra stdout output')
parser.add_argument('--no-simplify', dest='simplify', default=True, action='store_false', help='Skip onnx-simplifier pass (simplification runs by default).')
parser.add_argument('--seed', type=int, default=42, help='Random seed.')
parser.add_argument('--device', type=str, default="cuda", help='Target device.')


def print_ok(msg: str):
    print(f'{GREEN}{msg}{RESET}')


def _split_qkv_4d(qkv: torch.Tensor, B: int, N: int, num_heads: int, head_dim: int):
    """Split a fused QKV projection output into q, k, v without ever forming a 5D tensor.

    Mathematically equivalent to the stock timm implementation
    (``qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)``),
    verified numerically to match exactly. Splitting the last dim into 3 chunks first
    keeps every intermediate tensor at rank <= 4, which stock ViT attention violates.
    """
    attn_dim = num_heads * head_dim
    q, k, v = qkv.split(attn_dim, dim=-1)
    q = q.reshape(B, N, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(B, N, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(B, N, num_heads, head_dim).transpose(1, 2)
    return q, k, v


def _attention_forward_4d(self, x, attn_mask=None, is_causal=False):
    """Drop-in replacement for ``timm.layers.attention.Attention.forward`` that avoids
    the 5D reshape+permute the stock implementation uses to split fused QKV.
    """
    B, N, C = x.shape
    gate = self.gate(x).sigmoid() if self.gate is not None else None
    qkv = self.qkv(x)
    q, k, v = _split_qkv_4d(qkv, B, N, self.num_heads, self.head_dim)
    q, k = self.q_norm(q), self.k_norm(k)

    if self.fused_attn:
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.,
            is_causal=is_causal,
        )
    else:
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn_bias = resolve_self_attn_mask(N, attn, attn_mask, is_causal)
        attn = maybe_add_mask(attn, attn_bias)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

    x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
    x = self.norm(x)
    if gate is not None:
        x = x * gate
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def _attention_rope_forward_4d(self, x, rope=None, attn_mask=None, is_causal=False):
    """Drop-in replacement for ``timm.layers.attention.AttentionRope.forward`` that avoids
    the 5D reshape+permute the stock implementation uses when QKV is fused.

    The already-unfused (``qkv_fused=False``) branch is untouched since it never forms a
    5D tensor.
    """
    B, N, C = x.shape
    gate = self.gate(x).sigmoid() if self.gate is not None else None

    if self.qkv is not None:
        qkv = self.qkv(x)
        q, k, v = _split_qkv_4d(qkv, B, N, self.num_heads, self.head_dim)
    else:
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    q, k = self.q_norm(q), self.k_norm(k)

    if rope is not None:
        npt = self.num_prefix_tokens
        half = getattr(self, 'rotate_half', False)
        q = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)], dim=2).type_as(v)
        k = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)], dim=2).type_as(v)

    if self.fused_attn:
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.,
            is_causal=is_causal,
        )
    else:
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn_bias = resolve_self_attn_mask(N, attn, attn_mask, is_causal)
        attn = maybe_add_mask(attn, attn_bias)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

    x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
    x = self.norm(x)
    if gate is not None:
        x = x * gate
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


@contextlib.contextmanager
def patch_attention_to_4d():
    """Monkeypatch Attention/AttentionRope.forward for the duration of the `with` block so
    the fused-QKV path never creates a >4D tensor. Only rewrites the reshape/permute
    strategy; every projection, norm, and math op is untouched and weights are shared
    (this patches the class method, not per-instance state), so results are numerically
    identical to the stock implementation up to floating point op-order effects.
    """
    orig_attention_forward = Attention.forward
    orig_attention_rope_forward = AttentionRope.forward
    Attention.forward = _attention_forward_4d
    AttentionRope.forward = _attention_rope_forward_4d
    try:
        yield
    finally:
        Attention.forward = orig_attention_forward
        AttentionRope.forward = orig_attention_rope_forward


def build_model(args) -> torch.nn.Module:
    pretrained = not args.checkpoint
    model = timm.create_model(
        args.model,
        num_classes=args.num_classes,
        in_chans=3,
        pretrained=pretrained,
        checkpoint_path=args.checkpoint,
        exportable=True,
    )
    if args.reparam:
        model = reparameterize_model(model)
    model = model.to(args.device)
    model.eval()
    return model


def resolve_input_size(model, args) -> tuple:
    if args.input_size is not None:
        assert len(args.input_size) == 3, 'input-size should be D H W (channels, height, width)'
        return tuple(args.input_size)
    if args.img_size is not None:
        return 3, args.img_size, args.img_size
    assert hasattr(model, 'default_cfg'), 'Cannot find model default config, input size must be provided'
    return tuple(model.default_cfg['input_size'])


def export_static_onnx(model: torch.nn.Module, example_input: torch.Tensor, output_file: str, opset: int, verbose: bool):
    with torch.inference_mode():
        torch_outputs = model(example_input)
    if isinstance(torch_outputs, torch.Tensor):
        torch_outputs = (torch_outputs,)

    input_names = ['image']
    output_names = ['logits']

    torch.onnx.export(
        model,
        example_input,
        output_file,
        training=torch.onnx.TrainingMode.EVAL,
        export_params=True,
        verbose=verbose,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=None,
        opset_version=opset,
        do_constant_folding=True,
    )
    return torch_outputs, input_names, output_names


def simplify_onnx(output_file: str, example_input: torch.Tensor, input_names):
    """Fold constants and simplify the graph with onnx-simplifier, in place."""
    from onnxsim import simplify

    onnx_model = onnx.load(output_file)
    input_shapes = {input_names[0]: list(example_input.shape)}
    simplified_model, check_ok = simplify(onnx_model, overwrite_input_shapes=input_shapes)
    if not check_ok:
        raise ValueError('onnxsim simplification could not be verified (output mismatch)')
    onnx.save(simplified_model, output_file)


def _extract_shape(vi):
    dims = vi.type.tensor_type.shape.dim
    shape = []
    for d in dims:
        if d.HasField('dim_value'):
            shape.append(d.dim_value)
        else:
            shape.append(d.dim_param if d.dim_param else '?')
    return shape


def check_static_shapes(output_file: str, output_names):
    """Run shape inference, write the annotated model back to `output_file` so every
    node's shape is visible when inspecting the .onnx file (e.g. with Netron), and validate
    that EVERY node output in the graph (not just the final outputs) is static, <=4D, and
    has batch==1 whenever it is 4D.
    """
    onnx_model = onnx.load(output_file)
    inferred = onnx.shape_inference.infer_shapes(onnx_model, strict_mode=True)
    onnx.save(inferred, output_file)

    node_output_names = {name for node in inferred.graph.node for name in node.output}
    shape_by_name = {vi.name: _extract_shape(vi) for vi in inferred.graph.value_info}
    shape_by_name.update({vi.name: _extract_shape(vi) for vi in inferred.graph.output})

    errors = []
    for name in sorted(node_output_names):
        shape = shape_by_name.get(name)
        if shape is None:
            errors.append(f'Node output "{name}" missing shape info after inference')
            continue

        if any(not isinstance(s, int) for s in shape):
            errors.append(f'Node output "{name}" has non-static shape after inference: {shape}')
            continue

        if len(shape) > 4:
            errors.append(f'Node output "{name}" has {len(shape)} dims (> 4): {shape}')
            continue

        if len(shape) == 4 and shape[0] != 1:
            errors.append(f'Node output "{name}" is 4D but batch dim is {shape[0]} (must be 1): {shape}')
            continue

    for name in output_names:
        shape = shape_by_name.get(name)
        if shape is None:
            errors.append(f'Graph output "{name}" not found after shape inference')
            continue
        print_ok(f'  output "{name}" shape={shape}')

    if errors:
        raise ValueError(
            f'Shape validation failed ({len(errors)} violation(s) across {len(node_output_names)} node outputs):\n'
            + '\n'.join(f'  - {e}' for e in errors)
        )

    print_ok(f'  all {len(node_output_names)} node outputs are static, <=4D, and batch==1 when 4D')


def check_patch_equivalence(model: torch.nn.Module, example_input: torch.Tensor, atol: float, rtol: float):
    """Verify the 4D-reshape patched Attention/AttentionRope forward produces the same
    result as the stock timm implementation, on the same model/weights/input, before it
    is trusted as the reference for the ONNX export comparison.
    """
    with torch.inference_mode():
        original_outputs = model(example_input)
    with patch_attention_to_4d():
        with torch.inference_mode():
            patched_outputs = model(example_input)

    if isinstance(original_outputs, torch.Tensor):
        original_outputs = (original_outputs,)
    if isinstance(patched_outputs, torch.Tensor):
        patched_outputs = (patched_outputs,)

    for i, (orig, patched) in enumerate(zip(original_outputs, patched_outputs)):
        max_diff = (orig - patched).abs().max().item()
        np.testing.assert_allclose(
            orig.cpu().numpy(), patched.cpu().numpy(), atol=atol, rtol=rtol,
            err_msg=f'stock vs patched torch attention mismatch on output{i}',
        )
        print_ok(f'  output{i} stock-torch vs patched-torch max abs diff = {max_diff:.3e} (atol={atol:.1e}, rtol={rtol:.1e})')


def check_forward_parity(output_file: str, example_input: torch.Tensor, torch_outputs, output_names, atol: float, rtol: float):
    session = onnxruntime.InferenceSession(output_file, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    onnx_outputs = session.run(output_names, {input_name: example_input.cpu().numpy()})

    for name, torch_out, onnx_out in zip(output_names, torch_outputs, onnx_outputs):
        torch_np = torch_out.cpu().numpy()
        max_diff = np.abs(torch_np - onnx_out).max()
        np.testing.assert_allclose(
            torch_np, onnx_out, atol=atol, rtol=rtol,
            err_msg=f'torch vs onnx mismatch on output "{name}"',
        )
        print_ok(f'  output "{name}" max abs diff = {max_diff:.3e} (atol={atol:.1e}, rtol={rtol:.1e})')


def main():
    args = parser.parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f'==> Creating PyTorch {args.model} model on device={args.device}')
    model = build_model(args)

    input_size = resolve_input_size(model, args)
    torch.manual_seed(args.seed)
    example_input = torch.randn((1,) + input_size, requires_grad=False, device=args.device)
    print(f'==> Exporting with fixed input shape {tuple(example_input.shape)} (batch fixed to 1, opset={args.opset})')

    print(f'==> Verifying patched attention matches stock attention (atol={args.atol:.1e}, rtol={args.rtol:.1e})')
    check_patch_equivalence(model, example_input, args.atol, args.rtol)

    print('==> Patching Attention/AttentionRope to avoid >4D intermediate tensors during export')
    with patch_attention_to_4d():
        torch_outputs, input_names, output_names = export_static_onnx(
            model, example_input, args.output, args.opset, args.verbose,
        )

    if args.simplify:
        print('==> Running onnx-simplifier (constant folding + graph simplification)')
        simplify_onnx(args.output, example_input, input_names)

    print('==> Checking exported ONNX model')
    onnx_model = onnx.load(args.output)
    onnx.checker.check_model(onnx_model, full_check=True)

    print('==> Running shape inference (annotating all node shapes in the saved file) and validating output shapes')
    check_static_shapes(args.output, output_names)

    print(f'==> Comparing torch vs onnxruntime outputs (atol={args.atol:.1e}, rtol={args.rtol:.1e})')
    check_forward_parity(args.output, example_input, torch_outputs, output_names, args.atol, args.rtol)

    print_ok(f'==> Export OK: {args.output}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, AssertionError) as e:
        print(f'\nFAILED: {e}', file=sys.stderr)
        sys.exit(1)

