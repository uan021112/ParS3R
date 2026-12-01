# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import math

import torch
from einops import rearrange
from torch import nn

from .layers.block import Block
from .layers.patch_embed import PatchEmbed
from .layers.rope import PositionGetter, RotaryPositionEmbedding2D
from .reference_view_selector import reorder_by_reference, restore_original_order, select_reference_view


class DinoVisionTransformer(nn.Module):
    """ViT-G/14 with the alternating local/global attention used by DA3 Giant."""

    def __init__(self):
        super().__init__()
        self.embed_dim = 1536
        self.patch_start_idx = 1
        self.patch_size = 14
        self.interpolate_offset = 0.1
        self.interpolate_antialias = False
        self.alt_start = 13
        self.patch_embed = PatchEmbed(img_size=518, patch_size=self.patch_size, embed_dim=self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.camera_token = nn.Parameter(torch.randn(1, 2, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, self.embed_dim))
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()
        self.blocks = nn.ModuleList([
            Block(
                dim=self.embed_dim,
                num_heads=24,
                qkv_bias=True,
                init_values=1.0,
                qk_norm=i >= self.alt_start,
                rope=self.rope if i >= self.alt_start else None,
            ) for i in range(40)
        ])
        self.norm = nn.LayerNorm(self.embed_dim)

    def interpolate_pos_encoding(self, x, w, h):
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        M = int(math.sqrt(N))  # Recover the number of patches in each dimension
        assert N == M * M
        kwargs = {}
        if self.interpolate_offset:
            # Historical kludge: add a small number to avoid floating point error in the
            # interpolation, see https://github.com/facebookresearch/dino/issues/8
            # Note: still needed for backward-compatibility, the underlying operators are using
            # both output size and scale factors
            sx = float(w0 + self.interpolate_offset) / M
            sy = float(h0 + self.interpolate_offset) / M
            kwargs["scale_factor"] = (sx, sy)
        else:
            # Simply specify an output size instead of a scale factor
            kwargs["size"] = (w0, h0)
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, M, M, dim).permute(0, 3, 1, 2),
            mode="bicubic",
            antialias=self.interpolate_antialias,
            **kwargs,
        )
        assert (w0, h0) == patch_pos_embed.shape[-2:]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def _prepare_tokens(self, x):
        b, s, _, h, w = x.shape
        x = self.patch_embed(rearrange(x, "b s c h w -> (b s) c h w"))
        cls_token = self.cls_token.expand(b, s, -1).reshape(b * s, 1, self.embed_dim)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.interpolate_pos_encoding(x, h, w)
        return rearrange(x, "(b s) n c -> b s n c", b=b, s=s)

    def _prepare_rope(self, B, S, H, W, device):
        pos = None
        pos_nodiff = None
        if self.rope is not None:
            pos = self.position_getter(
                B * S, H // self.patch_size, W // self.patch_size, device=device
            )
            pos = rearrange(pos, "(b s) n c -> b s n c", b=B)
            pos_nodiff = torch.zeros_like(pos).to(pos.dtype)
            if self.patch_start_idx > 0:
                pos = pos + 1
                pos_special = pos.new_zeros((B * S, self.patch_start_idx, 2))
                pos_special = rearrange(pos_special, "(b s) n c -> b s n c", b=B)
                pos = torch.cat([pos_special, pos], dim=2)
                pos_nodiff = pos_nodiff + 1
                pos_nodiff = torch.cat([pos_special, pos_nodiff], dim=2)
        return pos, pos_nodiff


    def process_attention(self, x, block, attn_type="global", pos=None, attn_mask=None):
        b, s, n = x.shape[:3]
        if attn_type == "local":
            x = rearrange(x, "b s n c -> (b s) n c")
            if pos is not None:
                pos = rearrange(pos, "b s n c -> (b s) n c")
        elif attn_type == "global":
            x = rearrange(x, "b s n c -> b (s n) c")
            if pos is not None:
                pos = rearrange(pos, "b s n c -> b (s n) c")
        else:
            raise ValueError(f"Invalid attention type: {attn_type}")

        x = block(x, pos=pos, attn_mask=attn_mask)

        if attn_type == "local":
            x = rearrange(x, "(b s) n c -> b s n c", b=b, s=s)
        elif attn_type == "global":
            x = rearrange(x, "b (s n) c -> b s n c", b=b, s=s)
        return x

    def forward(self, x, out_layers):
        b, s, _, h, w = x.shape
        x = self._prepare_tokens(x)
        pos, pos_nodiff = self._prepare_rope(b, s, h, w, x.device)
        outputs = []
        ref = None
        for i, block in enumerate(self.blocks):
            if i == self.alt_start - 1 and s >= 3:
                ref = select_reference_view(x)
                x = reorder_by_reference(x, ref)
            if i == self.alt_start:
                ref_token = self.camera_token[:, :1].expand(b, -1, -1)
                src_token = self.camera_token[:, 1:].expand(b, s - 1, -1)
                x[:, :, 0] = torch.cat([ref_token, src_token], dim=1)

            if i >= self.alt_start and i % 2 == 1:
                x = self.process_attention(x, block, "global", pos=pos_nodiff)
            else:
                x = self.process_attention(x, block, "local", pos=pos if i >= self.alt_start else None)
                local_x = x

            if i in out_layers:
                tokens = torch.cat([local_x, x], dim=-1)
                if ref is not None:
                    tokens = restore_original_order(tokens, ref)
                camera = tokens[:, :, 0]
                tokens = torch.cat([
                    tokens[..., :self.embed_dim], self.norm(tokens[..., self.embed_dim:])
                ], dim=-1)
                outputs.append((tokens[..., 1:, :], camera))
        return tuple(outputs)


class DinoV2(nn.Module):
    """Keep the checkpoint's backbone.pretrained namespace."""

    def __init__(self):
        super().__init__()
        self.pretrained = DinoVisionTransformer()

    def forward(self, x):
        return self.pretrained(x, (19, 27, 33, 39))
