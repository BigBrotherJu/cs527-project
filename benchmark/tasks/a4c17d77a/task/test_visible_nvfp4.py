"""Visible correctness tests for FA2 attention over an NVFP4 KV cache: batch
prefill over a paged and a ragged KV cache, single prefill and tensor-core
decode, with an fp16 query and head_dim 128, against an fp32 reference that
decodes the NVFP4 bytes itself.

    pytest /task/test_visible_nvfp4.py -p no:cacheprovider

The cases follow the NVFP4 tests of the upstream test files (page sizes,
batch sizes, query and KV lengths, head counts), which build many FA2
modules unrelated to NVFP4 in their warm-up. Every case here runs on one of
the two modules that build_cmd compiles: FA2 batch prefill (which
tensor-core decode uses too) and FA2 single prefill, each with an fp16
query, NVFP4 KV, head_dim 128 and no positional encoding.
"""

import math

import pytest
import torch

import flashinfer

HEAD_DIM = 128
DTYPE = torch.float16
WORKSPACE_BYTES = 128 * 1024 * 1024
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# E4M3 encodings of 0.125, 0.25, 0.5 and 1.0.
SF_BYTES = [32, 40, 48, 56]


def _byte_pairs():
    """[256, 2] fp32: the two E2M1 values of a packed byte, low nibble
    first."""
    def nib(n):
        return -E2M1[n & 7] if n & 8 else E2M1[n & 7]
    return torch.tensor([[nib(b & 0xF), nib(b >> 4)] for b in range(256)])


def _dequant(packed, sf):
    """packed [..., d / 2], sf [..., d / 16] -> fp32 [..., d]."""
    pairs = _byte_pairs().to(packed.device)[packed.long()].flatten(-2)
    scale = sf.view(torch.float8_e4m3fn).float()
    return pairs * scale.repeat_interleave(16, dim=-1)


def _random_nvfp4(shape):
    """Packed bytes [*shape] (every E2M1 code, both signs) and scale bytes
    [*shape[:-1], shape[-1] / 8]."""
    packed = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
    idx = torch.randint(0, len(SF_BYTES), (*shape[:-1], shape[-1] // 8),
                        device="cuda")
    return packed, torch.tensor(SF_BYTES, dtype=torch.uint8,
                                device="cuda")[idx]


def _reference(q, k, v, causal):
    """q [qo, hq, d], k and v [kv, hkv, d] fp32 -> [qo, hq, d]. The causal
    mask is aligned to the bottom right."""
    qo_len, kv_len = q.shape[0], k.shape[0]
    group = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    if causal:
        i = torch.arange(qo_len, device=q.device).unsqueeze(1)
        j = torch.arange(kv_len, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(j > i + (kv_len - qo_len), float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)


def _check(out, ref):
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=1e-1)


def _paged(batch, kv_len, page_size, hkv):
    """A paged NHD NVFP4 KV cache of <batch> requests of <kv_len> tokens,
    the requests' pages shuffled in the pool. Returns (kv_cache,
    kv_cache_sf, kv_indptr, kv_indices, last_page_len, per-request fp32 K
    and V)."""
    pages = (kv_len + page_size - 1) // page_size
    num_pages = batch * pages
    kv_cache, kv_cache_sf = _random_nvfp4(
        (num_pages, 2, page_size, hkv, HEAD_DIM // 2))
    kv_indices = torch.randperm(num_pages, device="cuda").int()
    kv_indptr = torch.arange(batch + 1, dtype=torch.int32,
                             device="cuda") * pages
    last_page_len = torch.full((batch,), (kv_len - 1) % page_size + 1,
                               dtype=torch.int32, device="cuda")
    kv = _dequant(kv_cache, kv_cache_sf)  # [pages, 2, page, hkv, d]
    seqs = []
    for r in range(batch):
        ids = kv_indices[r * pages:(r + 1) * pages].long()
        seq = kv[ids].transpose(0, 1).reshape(2, -1, hkv, HEAD_DIM)
        seqs.append((seq[0, :kv_len], seq[1, :kv_len]))
    return kv_cache, kv_cache_sf, kv_indptr, kv_indices, last_page_len, seqs


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("kv_len", [128, 256])
@pytest.mark.parametrize("qo_len", [64, 128])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_paged_prefill_nvfp4(batch, kv_len, qo_len, page_size, causal):
    torch.manual_seed(0)
    hq, hkv = 4, 1
    kv_cache, kv_cache_sf, kv_indptr, kv_indices, last_page_len, seqs = \
        _paged(batch, kv_len, page_size, hkv)
    q = torch.randn(batch * qo_len, hq, HEAD_DIM, dtype=DTYPE, device="cuda")
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32,
                             device="cuda") * qo_len
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"), "NHD")
    wrapper.plan(qo_indptr, kv_indptr, kv_indices, last_page_len, hq, hkv,
                 HEAD_DIM, page_size, causal=causal, pos_encoding_mode="NONE",
                 logits_soft_cap=0.0, kv_data_type=torch.uint8,
                 q_data_type=DTYPE)
    out = wrapper.run(q, kv_cache, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=kv_cache_sf)
    for r, (k, v) in enumerate(seqs):
        rows = slice(r * qo_len, (r + 1) * qo_len)
        _check(out[rows], _reference(q[rows].float(), k, v, causal))


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("kv_len", [128, 256])
@pytest.mark.parametrize("qo_len", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_ragged_prefill_nvfp4(batch, kv_len, qo_len, causal):
    torch.manual_seed(1)
    hq, hkv = 4, 1
    k, k_sf = _random_nvfp4((batch * kv_len, hkv, HEAD_DIM // 2))
    v, v_sf = _random_nvfp4((batch * kv_len, hkv, HEAD_DIM // 2))
    q = torch.randn(batch * qo_len, hq, HEAD_DIM, dtype=DTYPE, device="cuda")
    qo_indptr = torch.arange(batch + 1, dtype=torch.int32,
                             device="cuda") * qo_len
    kv_indptr = torch.arange(batch + 1, dtype=torch.int32,
                             device="cuda") * kv_len
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"), "NHD")
    wrapper.plan(qo_indptr, kv_indptr, hq, hkv, HEAD_DIM, causal=causal,
                 pos_encoding_mode="NONE", logits_soft_cap=0.0,
                 kv_data_type=torch.uint8, q_data_type=DTYPE)
    out = wrapper.run(q, k, v, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=(k_sf, v_sf))
    k_dq, v_dq = _dequant(k, k_sf), _dequant(v, v_sf)
    for r in range(batch):
        rows = slice(r * qo_len, (r + 1) * qo_len)
        keys = slice(r * kv_len, (r + 1) * kv_len)
        _check(out[rows], _reference(q[rows].float(), k_dq[keys],
                                     v_dq[keys], causal))


@pytest.mark.parametrize("batch", [12, 17, 128])
@pytest.mark.parametrize("kv_len", [54, 97, 512, 2048])
@pytest.mark.parametrize("page_size", [1, 8, 16])
@pytest.mark.parametrize("num_qo_heads", [4, 32])
def test_tensor_core_decode_nvfp4(batch, kv_len, page_size, num_qo_heads):
    torch.manual_seed(2)
    hkv = 4
    kv_cache, kv_cache_sf, kv_indptr, kv_indices, last_page_len, seqs = \
        _paged(batch, kv_len, page_size, hkv)
    q = torch.randn(batch, num_qo_heads, HEAD_DIM, dtype=DTYPE, device="cuda")
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"), "NHD",
        use_tensor_cores=True)
    wrapper.plan(kv_indptr, kv_indices, last_page_len, num_qo_heads, hkv,
                 HEAD_DIM, page_size, pos_encoding_mode="NONE",
                 logits_soft_cap=0.0, kv_data_type=torch.uint8,
                 q_data_type=DTYPE)
    out = wrapper.run(q, kv_cache, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=kv_cache_sf)
    for r, (k, v) in enumerate(seqs):
        _check(out[r:r + 1], _reference(q[r:r + 1].float(), k, v, False))


@pytest.mark.parametrize("kv_len", [128, 256])
@pytest.mark.parametrize("qo_len", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_single_prefill_nvfp4(kv_len, qo_len, causal):
    torch.manual_seed(3)
    hq, hkv = 4, 1
    k, k_sf = _random_nvfp4((kv_len, hkv, HEAD_DIM // 2))
    v, v_sf = _random_nvfp4((kv_len, hkv, HEAD_DIM // 2))
    q = torch.randn(qo_len, hq, HEAD_DIM, dtype=DTYPE, device="cuda")
    out = flashinfer.single_prefill_with_kv_cache(
        q, k, v, causal=causal, pos_encoding_mode="NONE",
        logits_soft_cap=0.0, k_scale=1.0, v_scale=1.0,
        kv_cache_sf=(k_sf, v_sf), backend="fa2")
    _check(out, _reference(q.float(), _dequant(k, k_sf), _dequant(v, v_sf),
                           causal))
