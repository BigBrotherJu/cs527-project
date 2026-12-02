"""Hidden correctness tests for trtllm_fmha_v2_prefill with an FP8 query and
paged FP8 KV cache (Q_PAGED_KV_HND), bf16 output (evaluation only, never in
the image).

The visible FP8 tests use head_dim 128 and 256, sequences of 512 to 1024
tokens (8192 to 16384 in the skip-softmax test) laid out in contiguous
pages, page sizes 32 and 128, and only the causal and sliding-window masks.
These add head_dim 64, page size 64, ragged batches with very short
sequences and lengths that are not multiples of the page or the tile size,
pages scattered over a shuffled pool, and the non-causal (padding) and
chunked masks, against an fp32 reference that materializes the scores.
Evaluation runs them only on the task's supported_sm (task.toml), so they do
not check the GPU themselves.
"""

import math

import pytest
import torch

from flashinfer.prefill import trtllm_fmha_v2_prefill

FP8 = torch.float8_e4m3fn
SEQ_LENS = [1, 63, 130, 700, 1500]
WINDOW_LEFT = 127
CHUNK = 256


def _quantize(x):
    scale = x.abs().max().float() / 448.0
    return (x / scale).to(FP8), scale.item()


def _reference(q, q_scale, k_seqs, v_seqs, kv_scale, seq_lens, mask):
    """[tokens, hq, d] fp32 output; k_seqs / v_seqs are per-sequence
    [len, hkv, d] FP8 tensors."""
    hq, d = q.shape[1], q.shape[2]
    out, start = [], 0
    for n, k, v in zip(seq_lens, k_seqs, v_seqs):
        group = hq // k.shape[1]
        qs = q[start:start + n].float() * q_scale            # [n, hq, d]
        ks = (k.float() * kv_scale).repeat_interleave(group, dim=1)
        vs = (v.float() * kv_scale).repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qs, ks) / math.sqrt(d)
        i = torch.arange(n, device=q.device).unsqueeze(1)
        j = torch.arange(n, device=q.device).unsqueeze(0)
        if mask == "padding":
            allowed = torch.ones(n, n, dtype=torch.bool, device=q.device)
        elif mask == "causal":
            allowed = j <= i
        elif mask == "sliding_window":
            allowed = (j <= i) & (j >= i - WINDOW_LEFT)
        else:  # chunked
            allowed = (j <= i) & (j >= i // CHUNK * CHUNK)
        scores = scores.masked_fill(~allowed, float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vs))
        start += n
    return torch.cat(out)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("heads", [(8, 8), (32, 4)])
@pytest.mark.parametrize("page_size", [32, 64, 128])
@pytest.mark.parametrize("mask", ["causal", "padding", "sliding_window",
                                  "chunked"])
def test_fp8_paged_prefill_matches_reference(head_dim, heads, page_size,
                                             mask):
    torch.manual_seed(0)
    hq, hkv = heads
    dev = "cuda"
    batch = len(SEQ_LENS)
    seq_lens = torch.tensor(SEQ_LENS, dtype=torch.int32, device=dev)
    cum = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    cum[1:] = torch.cumsum(seq_lens, 0)
    total, max_len = sum(SEQ_LENS), max(SEQ_LENS)

    q, q_scale = _quantize(torch.randn(total, hq, head_dim, device=dev))

    # Each sequence's pages are scattered over a shuffled page pool.
    pages_needed = [(n + page_size - 1) // page_size for n in SEQ_LENS]
    max_pages = max(pages_needed)
    num_pages = sum(pages_needed) + 3
    pool = torch.randperm(num_pages, device=dev)
    kv, kv_scale = _quantize(torch.randn(num_pages, 2, hkv, page_size,
                                         head_dim, device=dev))
    block_tables = torch.zeros(batch, max_pages, dtype=torch.int32,
                               device=dev)
    k_seqs, v_seqs, used = [], [], 0
    for b, (n, p) in enumerate(zip(SEQ_LENS, pages_needed)):
        ids = pool[used:used + p]
        used += p
        block_tables[b, :p] = ids.int()
        # [p, 2, hkv, page, d] -> [p * page, hkv, d], first n tokens.
        seq = kv[ids].permute(1, 0, 3, 2, 4).reshape(
            2, p * page_size, hkv, head_dim)[:, :n]
        k_seqs.append(seq[0])
        v_seqs.append(seq[1])

    out = torch.zeros(total, hq, head_dim, dtype=torch.bfloat16, device=dev)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    sm_scale = 1.0 / math.sqrt(head_dim)
    trtllm_fmha_v2_prefill(
        (q, kv), "Q_PAGED_KV_HND", workspace_buffer=workspace,
        seq_lens=seq_lens, max_q_len=max_len, max_kv_len=max_len,
        bmm1_scale=sm_scale * q_scale * kv_scale, bmm2_scale=kv_scale,
        batch_size=batch, cum_seq_lens_q=cum, cum_seq_lens_kv=cum,
        block_tables=block_tables, out=out, out_dtype=torch.bfloat16,
        mask_mode=mask,
        window_left=WINDOW_LEFT if mask == "sliding_window" else -1,
        chunked_attention_size=CHUNK if mask == "chunked" else 0)

    ref = _reference(q, q_scale, k_seqs, v_seqs, kv_scale, SEQ_LENS, mask)
    torch.testing.assert_close(out.float(), ref, rtol=4e-2, atol=8e-2)
