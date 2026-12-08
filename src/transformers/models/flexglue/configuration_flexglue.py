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

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig


@strict
class FlexGlueConfig(PreTrainedConfig):
    r"""
    descriptor_dim (`int`, *optional*, defaults to 256):
        Feature width of the input descriptors and the source projection.
    filter_threshold (`float`, *optional*, defaults to 0.1):
        Cosine similarity must exceed this value to retain a match. Use a value between 0 and 1.
    """

    model_type = "flexglue"

    descriptor_dim: int = 256
    filter_threshold: float = 0.1

    def validate_architecture(self) -> None:
        """Validate the descriptor width and score threshold."""
        if self.descriptor_dim <= 0:
            raise ValueError("descriptor_dim must be positive.")
        if not 0 <= self.filter_threshold <= 1:
            raise ValueError("filter_threshold must be between 0 and 1.")


__all__ = ["FlexGlueConfig"]
