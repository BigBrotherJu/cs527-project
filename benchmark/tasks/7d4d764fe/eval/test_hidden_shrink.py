"""Hidden correctness tests for bgmv_moe_shrink (evaluation only, never in
the image).

The visible shrink tests use hidden sizes 768 and 2048, ranks 16 and 32 and
2, 8 or 64 pairs, start from a zeroed output, and reach per_pair_input only
through the LoRA-delta tests. These cover every compiled rank, hidden sizes
that are not a multiple of 256, pair counts exactly at and just above the
32-pair decode boundary and well above it, fp16, both per_pair_input modes,
two slices, pairs whose LoRA id is -1, padded sorted_token_ids entries
(== num_tokens), and accumulation into a non-zero output whose skipped rows
must stay untouched, all against an fp32 torch reference. Evaluation runs them
only on the task's supported_sm (task.toml), so they do not check the GPU
themselves.
"""

import pytest
import torch

from flashinfer.fused_moe.bgmv_moe import bgmv_moe_shrink, fill_w_ptr


def _inputs(rank, hidden, tokens, top_k, num_slices, dtype, per_pair_input,
            num_experts=8, num_loras=3, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    num_pairs = tokens * top_k
    # Weights scaled so that each output element is of order 1.
    lora_a = [
        torch.randn(num_loras, num_experts, rank, hidden, dtype=dtype,
                    device=dev, generator=g) * hidden ** -0.5
        for _ in range(num_slices)
    ]
    w_ptr = torch.zeros(num_slices, num_experts, dtype=torch.int64,
                        device=dev)
    lora_stride = 0
    for s in range(num_slices):
        lora_stride = fill_w_ptr(w_ptr, lora_a[s], num_experts, s)
    rows = num_pairs if per_pair_input else tokens
    x = torch.randn(rows, hidden, dtype=dtype, device=dev, generator=g)
    sorted_token_ids = torch.randperm(num_pairs, device=dev,
                                      generator=g) % tokens
    # Padding entries as produced by MoE alignment: token id == num_tokens,
    # to be skipped.
    sorted_token_ids[::7] = tokens
    expert_ids = torch.randint(0, num_experts, (num_pairs,), device=dev,
                               dtype=torch.int64, generator=g)
    lora_indices = torch.randint(0, num_loras, (tokens,), device=dev,
                                 dtype=torch.int64, generator=g)
    # No LoRA for these tokens. Starting at 2 keeps the single token of the
    # tokens == 1 case active.
    lora_indices[2::5] = -1
    # A non-zero output: shrink accumulates into it.
    y0 = torch.randn(num_slices, num_pairs, rank, dtype=dtype, device=dev,
                     generator=g) * 0.5
    return (x, lora_a, w_ptr, lora_stride, sorted_token_ids, expert_ids,
            lora_indices, y0)


def _reference(x, lora_a, sorted_token_ids, expert_ids, lora_indices,
               per_pair_input):
    """fp32 contributions [slices, pairs, rank] and the mask of the pairs
    that get one, computed one (LoRA, expert) group at a time."""
    tokens = lora_indices.numel()
    num_pairs = sorted_token_ids.numel()
    rank = lora_a[0].shape[2]
    valid = sorted_token_ids < tokens
    tok = sorted_token_ids.clamp(max=tokens - 1)
    lora = torch.where(valid, lora_indices[tok], -1)
    valid &= lora >= 0
    contrib = torch.zeros(len(lora_a), num_pairs, rank, dtype=torch.float32,
                          device=x.device)
    for l, e in torch.unique(torch.stack([lora, expert_ids])[:, valid],
                             dim=1).T.tolist():
        pairs = (valid & (lora == l) & (expert_ids == e)).nonzero().squeeze(1)
        rows = pairs if per_pair_input else tok[pairs]
        for s, w in enumerate(lora_a):
            contrib[s, pairs] = x[rows].float() @ w[l, e].float().T
    return contrib, valid


@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("hidden", [384, 2688, 4096])
@pytest.mark.parametrize("tokens", [1, 16, 17, 200])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("per_pair_input", [False, True])
def test_shrink_matches_reference(rank, hidden, tokens, dtype,
                                  per_pair_input):
    # top_k 2: 2, 32, 34 and 400 pairs.
    top_k = 2
    num_slices = 2 if hidden == 384 else 1
    (x, lora_a, w_ptr, lora_stride, sorted_token_ids, expert_ids,
     lora_indices, y0) = _inputs(rank, hidden, tokens, top_k, num_slices,
                                 dtype, per_pair_input)
    y = y0.clone()
    bgmv_moe_shrink(y, x, w_ptr, sorted_token_ids, expert_ids, lora_indices,
                    lora_stride, per_pair_input=per_pair_input)
    contrib, valid = _reference(x, lora_a, sorted_token_ids, expert_ids,
                                lora_indices, per_pair_input)
    torch.testing.assert_close(y[:, valid].float(),
                               y0[:, valid].float() + contrib[:, valid],
                               rtol=2e-2, atol=2e-2)
    # Skipped pairs keep their previous output exactly.
    torch.testing.assert_close(y[:, ~valid], y0[:, ~valid], rtol=0, atol=0)
