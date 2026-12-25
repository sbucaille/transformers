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
"""Image processor class for FlexGlue."""

import torch

from ...image_processing_backends import TorchvisionBackend
from ...image_utils import PILImageResampling


class FlexGlueImageProcessor(TorchvisionBackend):
    """Prepares grayscale image pairs. Mean and std have three values, also for one-channel images."""

    resample = PILImageResampling.BILINEAR
    size = {"height": 480, "width": 640}
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    do_resize = True
    do_rescale = True
    do_normalize = True

    def rescale_and_normalize(
        self,
        images: "torch.Tensor",
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float],
        image_std: float | list[float],
    ) -> "torch.Tensor":
        """Same as the base class, but keeps the pixels between 0 and 1 when there is no normalization."""
        image_mean, image_std, do_rescale = self._fuse_mean_std_and_rescale_factor(
            do_normalize=do_normalize,
            image_mean=image_mean,
            image_std=image_std,
            do_rescale=do_rescale,
            rescale_factor=rescale_factor,
            device=images.device,
        )
        if do_normalize:
            inplace = images.dtype != torch.float32
            images = self.normalize(images.to(torch.float32), image_mean, image_std, inplace=inplace)
        elif do_rescale:
            images = self.rescale(images, rescale_factor).clamp(0, 1)
        return images


__all__ = ["FlexGlueImageProcessor"]
