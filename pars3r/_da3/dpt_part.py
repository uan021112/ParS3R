# flake8: noqa E501
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .fusion import _make_fusion_block, _make_scratch
from .head_utils import (
    create_uv_grid,
    custom_interpolate,
    position_grid_to_embed,
)


class DualDPT(nn.Module):
    """
    Part-feature-only DPT head.

    Architectural notes:
      - Sky/object branches are removed.
      - `intermediate_layer_idx` is fixed to (0, 1, 2, 3).
      - Uses a dedicated part branch with image-texture guidance.
      - Returns a dict with a single configured key, e.g. `{ "part_feature": tensor }`.
    """

    @staticmethod
    def _channel_group_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
        num_groups = min(max_groups, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)

    def __init__(
        self,
        dim_in: int,
        *,
        patch_size: int = 14,
        part_feature_activation: str = "linear",
        features: int = 256,
        out_channels: Sequence[int] = (256, 512, 1024, 1024),
        pos_embed: bool = True,
        down_ratio: int = 1,
        head_names: Tuple[str, ...] | str = ("part_feat",),
        part_feature_dim: int = 0,
        predict_part_feature: bool = True,
    ) -> None:
        super().__init__()

        # -------------------- configuration --------------------
        self.patch_size = patch_size
        self.part_feature_activation = part_feature_activation
        self.pos_embed = pos_embed
        self.down_ratio = down_ratio

        self.part_feature_dim = part_feature_dim
        self.predict_part_feature = bool(predict_part_feature)

        # names ONLY come from config (no hard-coded strings elsewhere)
        if isinstance(head_names, str):
            head_names = (head_names,)
        else:
            head_names = tuple(head_names)
        if len(head_names) != 1:
            raise ValueError(f"dpt_part expects exactly one head name, got {head_names}")
        self.head_part_feature = head_names[0]

        # Always expect 4 scales; enforce intermediate idx = (0, 1, 2, 3)
        self.intermediate_layer_idx: Tuple[int, int, int, int] = (0, 1, 2, 3)

        # -------------------- token pre-norm + per-stage projection --------------------
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList(
            [nn.Conv2d(dim_in, oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )

        # -------------------- spatial re-sizers (align to common scale before fusion) --------------------
        # design: stage strides (x4, x2, x1, /2) relative to patch grid to align to a common pivot scale
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0
                ),
                nn.ConvTranspose2d(
                    out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0
                ),
                nn.Identity(),
                nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )

        # -------------------- scratch: stage adapters + fusion --------------------
        self.scratch = _make_scratch(list(out_channels), features, expand=False)

        self.scratch.refinenet1_part = _make_fusion_block(features)
        self.scratch.refinenet2_part = _make_fusion_block(features)
        self.scratch.refinenet3_part = _make_fusion_block(features)
        self.scratch.refinenet4_part = _make_fusion_block(features, has_residual=False)

        # Part branch texture guidance: project image features to a light 64-channel space,
        # then concatenate with l_rn and project back to the DPT feature width.
        self.part_texture_proj = nn.ModuleList(
            [
                nn.Conv2d(out_channels[0], 64, kernel_size=1, stride=1, padding=0),
                nn.Conv2d(out_channels[1], 64, kernel_size=1, stride=1, padding=0),
                nn.Conv2d(out_channels[2], 64, kernel_size=1, stride=1, padding=0),
                nn.Conv2d(out_channels[2], 64, kernel_size=1, stride=1, padding=0),
            ]
        )
        self.part_fuse_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(features + 64, features, kernel_size=1, stride=1, padding=0),
                    nn.ReLU(inplace=True),
                )
                for _ in range(4)
            ]
        )

        head_features_1 = features
        head_features_2 = 32

        # -------------------- conv stem (image branch) --------------------
        self.conv_stem4 = nn.Sequential(
            nn.Conv2d(3, out_channels[0] // 2, kernel_size=3, stride=2, padding=1),
            self._channel_group_norm(out_channels[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels[0] // 2, out_channels[0], kernel_size=3, stride=2, padding=1),
            self._channel_group_norm(out_channels[0]),
            nn.ReLU(inplace=True),
        )

        self.conv_stem8 = nn.Sequential(
            nn.Conv2d(out_channels[0], out_channels[1], kernel_size=3, stride=2, padding=1),
            self._channel_group_norm(out_channels[1]),
            nn.ReLU(inplace=True),
        )

        self.conv_stem16 = nn.Sequential(
            nn.Conv2d(out_channels[1], out_channels[2], kernel_size=3, stride=2, padding=1),
            self._channel_group_norm(out_channels[2]),
            nn.ReLU(inplace=True),
        )

        self.conv_stem32 = nn.Sequential(
            nn.Conv2d(out_channels[2], out_channels[2], kernel_size=3, stride=2, padding=1),
            self._channel_group_norm(out_channels[2]),
            nn.ReLU(inplace=True),
        )

        self.scratch.output_conv1_part = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
        )
        self.scratch.output_conv2_part = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, part_feature_dim, kernel_size=1, stride=1, padding=0),
        )

    # -------------------------------------------------------------------------
    # Public forward (supports frame chunking for memory)
    # -------------------------------------------------------------------------

    def forward(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        images: torch.Tensor,
        patch_start_idx: int,
        chunk_size: int = 8,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            aggregated_tokens_list: List of 4 tensors [B, S, T, C] from transformer.
            images:                [B, S, 3, H, W], in [0, 1].
            patch_start_idx:       Patch-token start in the token sequence (to drop non-patch tokens).
            frames_chunk_size:     Optional chunking along S for memory.

        Returns:
            Dict[str, Tensor] with keys based on `head_names`, e.g. `self.head_part_feature`
            Shapes:
              part:    [B, S, part_feature_dim, H/down_ratio, W/down_ratio]
        """
        B, S, N, C = feats[0][0].shape
        feats = [feat[0].reshape(B * S, N, C) for feat in feats]
        images = rearrange(images, "b s c h w -> (b s) c h w")
        if chunk_size is None or chunk_size >= S:
            out_dict = self._forward_impl(feats, H, W, images, patch_start_idx)
            out_dict = {k: v.reshape(B, S, *v.shape[1:]) for k, v in out_dict.items()}
            return out_dict
        out_dicts = []
        for s0 in range(0, B * S, chunk_size):
            s1 = min(s0 + chunk_size, B * S)
            out_dict = self._forward_impl(
                [feat[s0:s1] for feat in feats],
                H,
                W,
                images[s0:s1],
                patch_start_idx,
            )
            out_dicts.append(out_dict)
        out_dict = {
            k: torch.cat([out_dict[k] for out_dict in out_dicts], dim=0)
            for k in out_dicts[0].keys()
        }
        out_dict = {k: v.view(B, S, *v.shape[1:]) for k, v in out_dict.items()}
        return out_dict

    # -------------------------------------------------------------------------
    # Internal forward (single chunk)
    # -------------------------------------------------------------------------

    def _forward_impl(
        self,
        feats: List[torch.Tensor],
        H: int,
        W: int,
        images: torch.Tensor,
        patch_start_idx: int,
    ) -> dict[str, torch.Tensor]:
        B, _, C = feats[0].shape
        ph, pw = H // self.patch_size, W // self.patch_size
        resized_feats = []
        for stage_idx, take_idx in enumerate(self.intermediate_layer_idx):
            x = feats[take_idx][:, patch_start_idx:]
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape(B, C, ph, pw)  # [B*S, C, ph, pw]

            x = self.projects[stage_idx](x)
            if self.pos_embed:
                x = self._add_pos_embed(x, W, H)
            x = self.resize_layers[stage_idx](x)  # align scales
            resized_feats.append(x)

        # 2) Fuse pyramid
        fused_part = self._fuse(resized_feats, images)

        # 3) Upsample to target resolution and (optional) add pos-embed again
        h_out = int(ph * self.patch_size / self.down_ratio)
        w_out = int(pw * self.patch_size / self.down_ratio)

        out_dict = {}

        fused_part = custom_interpolate(
            fused_part, (h_out, w_out), mode="bilinear", align_corners=True
        )
        if self.pos_embed:
            fused_part = self._add_pos_embed(fused_part, W, H)

        part_logits = self.scratch.output_conv2_part(fused_part)
        out_dict[self.head_part_feature] = self._apply_activation_single(
            part_logits, self.part_feature_activation
        )
        return out_dict

    # -------------------------------------------------------------------------
    # Subroutines
    # -------------------------------------------------------------------------

    def _fuse(
        self,
        feats: List[torch.Tensor],
        images: torch.Tensor
        ) -> torch.Tensor:
        """
        Feature pyramid fusion.
        Returns:
            fused_part: Tensor at finest scale from the part branch
        """
        l1, l2, l3, l4 = feats

        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)

        if not self.predict_part_feature:
            raise ValueError("dpt_part requires predict_part_feature=True")

        conv_feat4 = self.conv_stem4(images)
        conv_feat8 = self.conv_stem8(conv_feat4)
        conv_feat16 = self.conv_stem16(conv_feat8)
        conv_feat32 = self.conv_stem32(conv_feat16)

        # level 4 -> 3
        part_out = self.scratch.refinenet4_part(
            self._fuse_part_feature(l4_rn, conv_feat32, 3),
            size=l3_rn.shape[2:],
        )

        # level 3 -> 2
        part_out = self.scratch.refinenet3_part(
            part_out,
            self._fuse_part_feature(l3_rn, conv_feat16, 2),
            size=l2_rn.shape[2:],
        )

        # level 2 -> 1
        part_out = self.scratch.refinenet2_part(
            part_out,
            self._fuse_part_feature(l2_rn, conv_feat8, 1),
            size=l1_rn.shape[2:],
        )

        # level 1 (final)
        part_out = self.scratch.refinenet1_part(
            part_out, self._fuse_part_feature(l1_rn, conv_feat4, 0)
        )
        part_out = self.scratch.output_conv1_part(part_out)

        return part_out

    def _fuse_part_feature(
        self,
        l_rn: torch.Tensor,
        conv_feat: torch.Tensor,
        level_idx: int,
    ) -> torch.Tensor:
        """
        Fuse light texture guidance into the part branch at the matching DPT scale.
        """
        conv_feat = self.part_texture_proj[level_idx](conv_feat)
        if conv_feat.shape[-2:] != l_rn.shape[-2:]:
            conv_feat = F.interpolate(
                conv_feat, size=l_rn.shape[-2:], mode="bilinear", align_corners=True
            )
        fused = torch.cat([l_rn, conv_feat], dim=1)
        return self.part_fuse_proj[level_idx](fused)

    def _add_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        """Simple UV positional embedding added to feature maps."""
        pw, ph = x.shape[-1], x.shape[-2]
        pe = create_uv_grid(pw, ph, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pe = position_grid_to_embed(pe, x.shape[1]) * ratio
        pe = pe.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pe

    def _apply_activation_single(
        self, x: torch.Tensor, activation: str = "linear"
    ) -> torch.Tensor:
        """
        Apply activation to single channel output, maintaining semantic consistency with value branch in multi-channel case.
        Supports: exp / relu / sigmoid / softplus / tanh / linear / expp1
        """
        act = activation.lower() if isinstance(activation, str) else activation
        if act == "exp":
            return torch.exp(x)
        if act == "expm1":
            return torch.expm1(x)
        if act == "expp1":
            return torch.exp(x) + 1
        if act == "relu":
            return torch.relu(x)
        if act == "sigmoid":
            return torch.sigmoid(x)
        if act == "softplus":
            return torch.nn.functional.softplus(x)
        if act == "tanh":
            return torch.tanh(x)
        # Default linear
        return x
