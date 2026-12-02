"""Hidden correctness tests for FA2 attention over an NVFP4 KV cache
(evaluation only, never in the image).

The visible NVFP4 tests clear the sign bit of every E2M1 value, use only the
scale bytes for 0.125 to 1.0, an fp16 query, head_dim 128, NHD layout and
equal-length requests. These use every E2M1 code with both signs, scale bytes
from zero through the E4M3 denormals up to 2.0, fp16 and bf16 queries,
head_dim 128 and 256, NHD and HND layouts, page sizes 16 and 64, and ragged
batches whose requests have different query and KV lengths (down to a single
token), for causal and non-causal prefill and tensor-core decode, against an
fp32 reference that decodes the bytes on its own. Evaluation runs them only on
the task's supported_sm (task.toml), so they do not check the GPU themselves.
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


def _reference(q, k, v, qo_len, causal):
    """q [qo_len, hq, d] and k, v [kv_len, hkv, d] fp32 -> [qo_len, hq, d]."""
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


@pytest.mark.parametrize("q_dtype,head_dim", [(torch.float16, 128),
                                              (torch.float16, 256),
                                              (torch.bfloat16, 128),
                                              (torch.bfloat16, 256)])
@pytest.mark.parametrize("kv_layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("mode", ["causal", "noncausal", "decode"])
@pytest.mark.parametrize("heads", [(8, 8), (32, 8)])
def test_nvfp4_kv_attention_matches_reference(q_dtype, head_dim, kv_layout,
                                              page_size, mode, heads):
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
    kv_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    kv_indptr[1:] = torch.cumsum(torch.tensor(pages, device=dev), 0)
    last_page_len = torch.tensor([(kv - 1) % page_size + 1 for _, kv in lens],
                                 dtype=torch.int32, device=dev)

    # Every byte value: all E2M1 codes with both signs. Scale bytes from 0
    # through the denormals (1..7) up to 0x40 = 2.0.
    if kv_layout == "NHD":
        shape = (num_pages, 2, page_size, hkv)
    else:
        shape = (num_pages, 2, hkv, page_size)
    kv_cache = torch.randint(0, 256, (*shape, head_dim // 2),
                             dtype=torch.uint8, device=dev)
    kv_cache_sf = torch.randint(0, 0x41, (*shape, head_dim // 16),
                                dtype=torch.uint8, device=dev)

    total_q = sum(qo for qo, _ in lens)
    q = torch.randn(total_q, hq, head_dim, dtype=q_dtype, device=dev)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    common = dict(pos_encoding_mode="NONE", logits_soft_cap=0.0,
                  kv_data_type=torch.uint8, q_data_type=q_dtype)
    if mode == "decode":
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, kv_layout, use_tensor_cores=True)
        wrapper.plan(kv_indptr, pool, last_page_len, hq, hkv, head_dim,
                     page_size, **common)
    else:
        qo_indptr = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
        qo_indptr[1:] = torch.cumsum(
            torch.tensor([qo for qo, _ in lens], device=dev), 0)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace,
                                                                 kv_layout)
        wrapper.plan(qo_indptr, kv_indptr, pool, last_page_len, hq, hkv,
                     head_dim, page_size, causal=mode == "causal", **common)
    out = wrapper.run(q, kv_cache, k_scale=1.0, v_scale=1.0,
                      kv_cache_sf=kv_cache_sf)

    kv = _dequant(kv_cache, kv_cache_sf)
    if kv_layout == "HND":
        kv = kv.transpose(2, 3)  # -> [pages, 2, page, hkv, d]
    q0 = 0
    for r, (qo, kv_len) in enumerate(lens):
        ids = pool[kv_indptr[r]:kv_indptr[r + 1]].long()
        seq = kv[ids].transpose(0, 1).reshape(2, -1, hkv, head_dim)[:, :kv_len]
        ref = _reference(q[q0:q0 + qo].float(), seq[0], seq[1], qo,
                         causal=mode == "causal")
        torch.testing.assert_close(out[q0:q0 + qo].float(), ref,
                                   rtol=5e-2, atol=1e-1)
        q0 += qo
