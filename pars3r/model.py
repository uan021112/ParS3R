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

"""The RGB-only DA3Part Giant model and its strict checkpoint loader."""

from collections.abc import Mapping
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import nn

from ._da3.cam_dec import CameraDec
from ._da3.cam_enc import CameraEnc
from ._da3.dinov2 import DinoV2
from ._da3.dpt_part import DualDPT as PartHead
from ._da3.dualdpt import DualDPT as DepthHead
from ._da3.transform import affine_inverse, pose_encoding_to_extri_intri


def _apply_native_sky_depth(output):
    # This Giant head normally has no sky prediction, exactly as in DA3.
    if "sky" not in output:
        return
    non_sky = output["sky"] < 0.3
    if non_sky.sum() <= 10 or (~non_sky).sum() <= 10:
        return
    depths = output["depth"][non_sky]
    if depths.numel() > 100_000:
        depths = depths[torch.randint(depths.numel(), (100_000,), device=depths.device)]
    depth = output["depth"].clone()
    depth[~non_sky] = torch.quantile(depths, 0.99)
    output["depth"] = depth


class _DA3PartGiant(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DinoV2()
        head = dict(dim_in=3072, features=256, out_channels=(256, 512, 1024, 1024))
        self.head = DepthHead(**head, output_dim=2)
        self.part_head = PartHead(**head, part_feature_dim=16, part_feature_activation="linear")
        self.cam_dec = CameraDec(dim_in=3072)
        # Not called with RGB-only inputs, but part of the trained state.
        self.cam_enc = CameraEnc(dim_out=1536)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> dict:
        """Infer from [B,V,3,H,W] float32 RGB in [0,1]; H and W are multiples of 14."""
        h, w = x.shape[-2:]
        feats = self.backbone(x)
        # Match DA3's mixed-precision boundary: only the backbone uses caller autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            output = self.head(feats, h, w, patch_start_idx=0)
            output.update(self.part_head(feats, h, w, x, patch_start_idx=0))
            pose = self.cam_dec(feats[-1][1])
            c2w, output["intrinsics"] = pose_encoding_to_extri_intri(pose, (h, w))
            output["extrinsics"] = affine_inverse(c2w)
        _apply_native_sky_depth(output)
        output["aux"] = {}
        return output


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path), device="cpu")
    else:
        # Modern PyTorch checkpoints can stay file-backed until needed. Also accept
        # legacy non-zip state dict files, which do not support mmap.
        raw = torch.load(path, map_location="cpu", mmap=is_zipfile(path), weights_only=True)
    if isinstance(raw, Mapping):
        for wrapper in ("model", "state_dict", "model_state_dict"):
            if isinstance(raw.get(wrapper), Mapping):
                raw = raw[wrapper]
                break
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected a model state dictionary in {path}")
    state = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"Invalid parameter {key!r} in {path}; expected a named tensor")
        name = key.removeprefix("module.")
        if name in state:
            raise ValueError(f"Duplicate parameter {name!r} after removing module. prefix in {path}")
        state[name] = value
    return state


def load_model(checkpoint: str | Path, device: str | torch.device) -> nn.Module:
    """Load a complete 16-D DA3Part Giant checkpoint onto ``device`` in eval mode.

    Accepts safetensors and PyTorch tensor dictionaries, including the common
    ``model``/``state_dict``/``model_state_dict`` wrappers and DDP prefixes.
    Missing, unexpected or incorrectly shaped tensors are errors. No weights
    are downloaded. As with the reference, inference parameters are float32.
    """
    state = _load_state(Path(checkpoint).expanduser())
    # No second 5 GB randomly initialized model on CPU or on the inference GPU.
    with torch.device("meta"):
        model = _DA3PartGiant()
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    if missing or unexpected:
        raise RuntimeError(f"Incompatible DA3Part Giant checkpoint. Missing: {missing}; unexpected: {unexpected}")
    model.load_state_dict(state, strict=True, assign=True)
    del state, expected
    return model.to(device=device, dtype=torch.float32).eval()
