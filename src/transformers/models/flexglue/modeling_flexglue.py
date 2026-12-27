# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass

import torch
from torch import nn

from ... import initialization as init
from ...modeling_utils import PreTrainedModel
from ...utils import ModelOutput, can_return_tuple
from .configuration_flexglue import FlexGlueConfig


@dataclass
class FlexGlueKeypointMatchingOutput(ModelOutput):
    r"""
    matches (`torch.Tensor` of shape `(batch_size, 2, num_queries)`):
        Index of the paired output keypoint in the other image, or -1 for a rejected query.
    matching_scores (`torch.Tensor` of shape `(batch_size, 2, num_queries)`):
        Cosine similarity for retained pairs and zero for rejected pairs. Both sides contain the same scores.
    keypoints (`torch.Tensor` of shape `(batch_size, 2, num_queries, 2)`):
        Paired (x, y) coordinates normalized to [0, 1]. Use the match indices to discard rejected pairs.
    mask (`torch.Tensor` of shape `(batch_size, 2, num_queries)`):
        True for populated keypoint slots. This draft uses one slot per query on both sides without padding.
    """

    matches: torch.Tensor | None = None
    matching_scores: torch.Tensor | None = None
    keypoints: torch.Tensor | None = None
    mask: torch.Tensor | None = None


class FlexGlueForKeypointMatching(PreTrainedModel):
    """Descriptor-only demonstration of the coarse sparse-to-dense search in [FlexGlue](https://arxiv.org/abs/2610.32976).

    This draft computes one-way cosine matches on caller-supplied descriptors. Multiple queries can select
    the same target cell. An identity-initialized projection maps source descriptors into the target space.
    The result uses cell centers and a cosine threshold. The full model uses a learned
    extractor, context aggregation, subpixel readout, cycle verification, and covisibility scoring.
    """

    config: FlexGlueConfig
    config_class = FlexGlueConfig
    main_input_name = "query_descriptors"

    def __init__(self, config: FlexGlueConfig) -> None:
        super().__init__(config)
        self.query_projection = nn.Linear(config.descriptor_dim, config.descriptor_dim, bias=False)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if module is self.query_projection:
            init.eye_(module.weight)
        else:
            super()._init_weights(module)

    @can_return_tuple
    def forward(
        self,
        query_descriptors: torch.Tensor,
        query_keypoints: torch.Tensor,
        target_features: torch.Tensor,
    ) -> FlexGlueKeypointMatchingOutput:
        r"""
        query_descriptors (`torch.Tensor` of shape `(batch_size, num_queries, channels)`):
            Precomputed source descriptors at the input keypoints. Channels must equal descriptor_dim.
        query_keypoints (`torch.Tensor` of shape `(batch_size, num_queries, 2)`):
            Source keypoints in (x, y) order and normalized to [0, 1].
        target_features (`torch.Tensor` of shape `(batch_size, channels, height, width)`):
            Dense target descriptors. Both spatial dimensions must be positive.
        """
        batch_size, num_queries, channels = query_descriptors.shape
        if channels != self.config.descriptor_dim:
            raise ValueError("query_descriptors must have descriptor_dim channels.")
        if query_keypoints.shape != (batch_size, num_queries, 2):
            raise ValueError("query_keypoints must have shape (batch_size, num_queries, 2).")
        if target_features.ndim != 4 or target_features.shape[:2] != (batch_size, channels):
            raise ValueError("target_features must have shape (batch_size, channels, height, width).")

        height, width = target_features.shape[-2:]
        if min(height, width) == 0:
            raise ValueError("target_features must have positive height and width.")

        source = nn.functional.normalize(self.query_projection(query_descriptors), dim=-1, eps=1e-6)
        target = nn.functional.normalize(target_features.flatten(2), dim=1, eps=1e-6)
        scores, grid_indices = (source @ target).max(dim=-1)
        scores = scores.clamp(-1, 1)

        target_x = (grid_indices.remainder(width) + 0.5) / width
        target_y = (grid_indices.div(width, rounding_mode="floor") + 0.5) / height
        target_keypoints = torch.stack((target_x, target_y), dim=-1).to(query_keypoints.dtype)
        keypoints = torch.stack((query_keypoints, target_keypoints), dim=1)

        valid = scores > self.config.filter_threshold
        paired_indices = torch.arange(num_queries, device=scores.device).expand_as(grid_indices)
        matches = paired_indices.masked_fill(~valid, -1)
        matching_scores = scores.masked_fill(~valid, 0)
        return FlexGlueKeypointMatchingOutput(
            matches=matches.unsqueeze(1).expand(-1, 2, -1),
            matching_scores=matching_scores.unsqueeze(1).expand(-1, 2, -1),
            keypoints=keypoints,
            mask=torch.ones_like(keypoints[..., 0], dtype=torch.bool),
        )


__all__ = ["FlexGlueForKeypointMatching"]
