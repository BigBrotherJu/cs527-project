"""Hidden correctness tests for FA2 attention over an NVFP4 KV cache
(evaluation only, never in the image).

The visible NVFP4 tests clear the sign bit of every E2M1 value, use only the
scale bytes for 0.125 to 1.0, an fp16 query, head_dim 128, NHD layout and
equal-length requests. These use every E2M1 code with both signs, scale bytes
from zero through the E4M3 denormals up to 2.0, fp16 and bf16 queries,
head_dim 128 and 256 and a 256 / 128 query-key / value split, NHD and HND
layouts, page sizes 16 and 64, and ragged batches whose requests have
different query and KV lengths (down to a single token, so every query tile
size the planner picks), for causal and non-causal prefill and tensor-core
decode over a paged KV cache, ragged batch prefill and single prefill, against
an fp32 reference that decodes the bytes on its own. Head_dim 64 is left
out: NVFP4 prefill at head_dim 64 already gives wrong results on the
unmodified code (SM90). Evaluation runs them only on the task's supported_sm
(task.toml), so they do not check the GPU themselves.
"""

import math

import pytest
import torch

import flashinfer

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Per request: (query tokens, KV tokens) for prefill; decode uses the KV
# lengths with one query token each.
PREFILL_LENS = [(1, 1), (5, 37), (64, 64), (100, 300), (257, 513)]
DECODE_KV_LENS = [1, 37, 300, 1000, 2049]
WORKSPACE_BYTES = 128 * 1024 * 1024


def _e4m3_table():
    """fp32 value of every E4M3 byte 0..127 (non-negative; 0x7F is NaN)."""
    vals = []
    for byte in range(128):
        e, m = byte >> 3, byte & 7
        vals.append(m / 8 * 2.0 ** -6 if e == 0
                    else (1 + m / 8) * 2.0 ** (e - 7))
    return torch.tensor(vals)


def _byte_pairs():
    """[256, 2] fp32: the two E2M1 values of a packed byte, low nibble first."""
    def nib(n):
        return -E2M1[n & 7] if n & 8 else E2M1[n & 7]
    return torch.tensor([[nib(b & 0xF), nib(b >> 4)] for b in range(256)])


def _dequant(packed, sf):
    """packed [..., d / 2], sf [..., d / 16] -> fp32 [..., d]."""
    pairs = _byte_pairs().to(packed.device)[packed.long()].flatten(-2)
    scale = _e4m3_table().to(packed.device)[sf.long()]
    return pairs * scale.repeat_interleave(16, dim=-1)


def _random_nvfp4(shape, dev):
    """Packed bytes [*shape] (every E2M1 code, both signs) and scale bytes
    [*shape[:-1], shape[-1] / 8] from 0 through the denormals up to 0x40 =
    2.0."""
    packed = torch.randint(0, 256, shape, dtype=torch.uint8, device=dev)
    sf = torch.randint(0, 0x41, (*shape[:-1], shape[-1] // 8),
                       dtype=torch.uint8, device=dev)
    return packed, sf


def _reference(q, k, v, qo_len, causal):
    """q [qo_len, hq, dqk], k [kv_len, hkv, dqk], v [kv_len, hkv, dvo] fp32
    -> [qo_len, hq, dvo]. The causal mask is aligned to the bottom right."""
    kv_len, hkv, d = k.shape
    group = q.shape[1] // hkv
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
    if causal:
        i = torch.arange(qo_len, device=q.device).unsqueeze(1)
        j = torch.arange(kv_len, device=q.device).unsqueeze(0)
        scores = scores.masked_fill(j > i + (kv_len - qo_len), float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)


def _check(out, ref):
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=1e-1)


def _indptr(lengths, dev):
    indptr = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=dev)
    indptr[1:] = torch.cumsum(torch.tensor(lengths, device=dev), 0)
    return indptr


@pytest.mark.parametrize("q_dtype,head_dim", [(torch.float16, 128),
                                              (torch.float16, 256),
                                              (torch.bfloat16, 128),
                                              (torch.bfloat16, 256)])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("mode", ["causal", "noncausal", "decode"])
@pytest.mark.parametrize("heads", [(8, 8), (32, 8)])
def test_nvfp4_paged_kv_attention_matches_reference(q_dtype, head_dim,
                                                    kv_layout, page_size,
                                                    mode, heads):
    torch.manual_seed(0)
    dev = "cuda"
    hq, hkv = heads
    if mode == "decode":
        lens = [(1, n) for n in DECODE_KV_LENS]
    else:
        lens = PREFILL_LENS
    batch = len(lens)
    pages = [(kv + page_size - 1) // page_size for _, kv in lens]
    num_pages = sum(pages)

    # Requests' pages are interleaved in a shuffled pool.
    pool = torch.randperm(num_pages, device=dev).int()
    kv_indptr = _indptr(pages, dev)
    last_page_len = torch.tensor([(kv - 1) % page_size + 1 for _, kv in lens],
                                 dtype=torch.int32, device=dev)

    if kv_layout == "NHD":
        shape = (num_pages, 2, page_size, hkv)
    else:
        shape = (num_pages, 2, hkv, page_size)
    kv_cache, kv_cache_sf = _random_nvfp4((*shape, head_dim // 2), dev)

    total_q = sum(qo for qo, _ in lens)
    q = torch.randn(total_q, hq, head_dim, dtype=q_dtype, device=dev)
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    common = dict(pos_encoding_mode="NONE", logits_soft_cap=0.0,
                  kv_data_type=torch.uint8, q_data_type=q_dtype)
    if mode == "decode":
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, kv_layout, use_tensor_cores=True)
        wrapper.plan(kv_indptr, pool, last_page_len, hq, hkv, head_dim,
                     page_size, **common)
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace,
                                                                 kv_layout)
        wrapper.plan(_indptr([qo for qo, _ in lens], dev), kv_indptr, pool,
                     last_page_len, hq, hkv, head_dim, page_size,
                     causal=mode == "causal", **common)
    out = wrapper.run(q, kv_cache, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=kv_cache_sf)

    kv = _dequant(kv_cache, kv_cache_sf)
    if kv_layout == "HND":
        kv = kv.transpose(2, 3)  # -> [pages, 2, page, hkv, d]
    q0 = 0
    for r, (qo, kv_len) in enumerate(lens):
        ids = pool[kv_indptr[r]:kv_indptr[r + 1]].long()
        seq = kv[ids].transpose(0, 1).reshape(2, -1, hkv, head_dim)[:, :kv_len]
        _check(out[q0:q0 + qo], _reference(q[q0:q0 + qo].float(), seq[0],
                                           seq[1], qo,
                                           causal=mode == "causal"))
        q0 += qo


@pytest.mark.parametrize("q_dtype,head_dim", [(torch.float16, 128),
                                              (torch.bfloat16, 256)])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("heads", [(8, 8), (32, 8)])
def test_nvfp4_ragged_kv_attention_matches_reference(q_dtype, head_dim,
                                                     causal, heads):
    torch.manual_seed(1)
    dev = "cuda"
    hq, hkv = heads
    lens = PREFILL_LENS
    total_q = sum(qo for qo, _ in lens)
    total_kv = sum(kv for _, kv in lens)
    k, k_sf = _random_nvfp4((total_kv, hkv, head_dim // 2), dev)
    v, v_sf = _random_nvfp4((total_kv, hkv, head_dim // 2), dev)
    q = torch.randn(total_q, hq, head_dim, dtype=q_dtype, device=dev)

    qo_indptr = _indptr([qo for qo, _ in lens], dev)
    kv_indptr = _indptr([kv for _, kv in lens], dev)
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
    wrapper.plan(qo_indptr, kv_indptr, hq, hkv, head_dim, causal=causal,
                 pos_encoding_mode="NONE", logits_soft_cap=0.0,
                 kv_data_type=torch.uint8, q_data_type=q_dtype)
    out = wrapper.run(q, k, v, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=(k_sf, v_sf))

    k_dq, v_dq = _dequant(k, k_sf), _dequant(v, v_sf)
    for r, (qo, _) in enumerate(lens):
        qs = slice(qo_indptr[r].item(), qo_indptr[r + 1].item())
        ks = slice(kv_indptr[r].item(), kv_indptr[r + 1].item())
        _check(out[qs], _reference(q[qs].float(), k_dq[ks], v_dq[ks], qo,
                                   causal))


@pytest.mark.parametrize("q_dtype,head_dim", [(torch.float16, 128),
                                              (torch.bfloat16, 128),
                                              (torch.float16, 256)])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("qo_len,kv_len", [(7, 300), (64, 64), (200, 1000)])
def test_nvfp4_single_prefill_matches_reference(q_dtype, head_dim, causal,
                                                qo_len, kv_len):
    torch.manual_seed(2)
    dev = "cuda"
    hq, hkv = 32, 8
    k, k_sf = _random_nvfp4((kv_len, hkv, head_dim // 2), dev)
    v, v_sf = _random_nvfp4((kv_len, hkv, head_dim // 2), dev)
    q = torch.randn(qo_len, hq, head_dim, dtype=q_dtype, device=dev)
    out = flashinfer.single_prefill_with_kv_cache(
        q, k, v, causal=causal, pos_encoding_mode="NONE",
        logits_soft_cap=0.0, k_scale=1.0, v_scale=1.0,
        kv_cache_sf=(k_sf, v_sf), backend="fa2")
    _check(out, _reference(q.float(), _dequant(k, k_sf), _dequant(v, v_sf),
                           qo_len, causal))


@pytest.mark.parametrize("causal", [True, False])
def test_nvfp4_paged_kv_asymmetric_head_dim_matches_reference(causal):
    """head_dim_qk 256, head_dim_vo 128: separate K and V page pools."""
    torch.manual_seed(3)
    dev = "cuda"
    hq, hkv, dqk, dvo, page_size = 16, 8, 256, 128, 16
    lens = PREFILL_LENS
    pages = [(kv + page_size - 1) // page_size for _, kv in lens]
    num_pages = sum(pages)
    pool = torch.randperm(num_pages, device=dev).int()
    kv_indptr = _indptr(pages, dev)
    last_page_len = torch.tensor([(kv - 1) % page_size + 1 for _, kv in lens],
                                 dtype=torch.int32, device=dev)
    k, k_sf = _random_nvfp4((num_pages, page_size, hkv, dqk // 2), dev)
    v, v_sf = _random_nvfp4((num_pages, page_size, hkv, dvo // 2), dev)
    total_q = sum(qo for qo, _ in lens)
    q = torch.randn(total_q, hq, dqk, dtype=torch.bfloat16, device=dev)

    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
    wrapper.plan(_indptr([qo for qo, _ in lens], dev), kv_indptr, pool,
                 last_page_len, hq, hkv, dqk, page_size, head_dim_vo=dvo,
                 causal=causal, pos_encoding_mode="NONE", logits_soft_cap=0.0,
                 kv_data_type=torch.uint8, q_data_type=torch.bfloat16)
    out = wrapper.run(q, (k, v), k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=(k_sf, v_sf))
    assert out.shape == (total_q, hq, dvo)

    k_dq, v_dq = _dequant(k, k_sf), _dequant(v, v_sf)
    q0 = 0
    for r, (qo, kv_len) in enumerate(lens):
        ids = pool[kv_indptr[r]:kv_indptr[r + 1]].long()
        ks = k_dq[ids].reshape(-1, hkv, dqk)[:kv_len]
        vs = v_dq[ids].reshape(-1, hkv, dvo)[:kv_len]
        _check(out[q0:q0 + qo], _reference(q[q0:q0 + qo].float(), ks, vs, qo,
                                           causal))
        q0 += qo
