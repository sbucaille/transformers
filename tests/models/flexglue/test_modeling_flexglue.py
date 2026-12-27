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
from transformers import AutoConfig
from transformers.testing_utils import require_torch
from transformers.utils import is_torch_available


if is_torch_available():
    import torch

    from transformers import AutoModelForKeypointMatching, FlexGlueForKeypointMatching


@require_torch
def test_auto_model_matches_sparse_queries_against_dense_cpu_features() -> None:
    config = AutoConfig.for_model("flexglue", descriptor_dim=3, filter_threshold=0.5)
    model = AutoModelForKeypointMatching.from_config(config).eval()
    query_descriptors = torch.tensor([[[0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [3.0, 0.0, 0.0]]], device="cpu")
    query_keypoints = torch.tensor([[[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]]], device="cpu")
    target_features = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]], device="cpu")

    with torch.inference_mode():
        output = model(query_descriptors, query_keypoints, target_features)

    assert isinstance(model, FlexGlueForKeypointMatching)
    torch.testing.assert_close(model.query_projection.weight, torch.eye(3))
    torch.testing.assert_close(output.matches, torch.tensor([[[0, -1, 2], [0, -1, 2]]]))
    torch.testing.assert_close(output.matching_scores, torch.tensor([[[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]]))
    torch.testing.assert_close(output.mask, torch.ones((1, 2, 3), dtype=torch.bool))
    torch.testing.assert_close(output.keypoints[:, 0], query_keypoints)
    torch.testing.assert_close(output.keypoints[:, 1, [0, 2]], torch.tensor([[[0.75, 0.5], [0.25, 0.5]]]))


@require_torch
def test_auto_model_returns_empty_tuple_outputs_for_no_queries() -> None:
    model = AutoModelForKeypointMatching.from_config(AutoConfig.for_model("flexglue", descriptor_dim=3)).eval()
    query_descriptors = torch.empty((2, 0, 3), device="cpu")
    query_keypoints = torch.empty((2, 0, 2), device="cpu")
    target_features = torch.ones((2, 3, 1, 2), device="cpu")

    with torch.inference_mode():
        matches, scores, keypoints, mask = model(
            query_descriptors, query_keypoints, target_features, return_dict=False
        )

    assert matches.shape == scores.shape == mask.shape == (2, 2, 0)
    assert keypoints.shape == (2, 2, 0, 2)


@require_torch
def test_query_projection_changes_the_selected_target_cell() -> None:
    model = AutoModelForKeypointMatching.from_config(AutoConfig.for_model("flexglue", descriptor_dim=2)).eval()
    query = torch.tensor([[[1.0, 0.0]]], device="cpu")
    keypoint = torch.tensor([[[0.5, 0.5]]], device="cpu")
    targets = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], device="cpu")

    with torch.inference_mode():
        model.query_projection.weight.copy_(torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        output = model(query, keypoint, targets)

    torch.testing.assert_close(output.keypoints[:, 1], torch.tensor([[[0.75, 0.5]]]))
