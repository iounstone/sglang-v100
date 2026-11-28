"""SM70 QSA grouped Page4 prefill route (Tensor-Core MMA on Volta).

Every 8 query rows are planned as one group: their selected KV positions are
resolved to 4-token microblocks of the paged cache, packed into a compact
table, and consumed by ``grouped_sparse_page4_fwd`` which runs the softmax
and P@V reduction on V100 tensor cores.  Measured against the in-tree
``sm70_cuda_qsa_prefill`` scalar route on a 4xV100 SXM2 node (TP4, 6 query
heads, head_dim 256, fp16 KV):

    rows   plan ms   fwd ms   e2e ms   in-tree ms   speedup
    7168     1.08     6.80    7.89      26.19       3.32x
   14336     1.92    13.26   15.18      55.44       3.65x

The route is opt-in through ``SGLANG_SM70_QSA_PAGE4=1`` and silently falls
back to the existing path whenever any contract is not met, so a partially
matching build can never produce wrong output.
"""

from __future__ import annotations

import functools
import os
import time
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# Kernel contracts (kernel/flash_decode_paged.cu).
_QUERIES_PER_GROUP = 8        # kGroupedSparseQueries
_SELECTION_WIDTH = 2051       # logical_indices.size(1), hard-coded
_OUTPUT_WIDTH = 4160          # >= kGroupedSparseMaxEntries + category padding
_HEAD_DIM = 256               # kGroupedVerifyHeadDim
_PAGE4 = 4                    # tokens per microblock

class _BoolEnv:
    """Cheap env probe, read once per prefill call at most."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._v = None

    def get(self) -> bool:
        if self._v is None:
            self._v = os.environ.get(self.name, "0") not in ("", "0", "false")
        return self._v


_STATS_ENV = _BoolEnv("SGLANG_SM70_QSA_PAGE4_STATS")
_page4_logged = False
_stats_logged = False
_plan_cache: dict = {}
# Cumulative timings, enabled by SGLANG_SM70_QSA_PAGE4_STATS=1.
_P4_STATS = {"plan": 0.0, "fwd": 0.0, "n": 0, "rows": 0}


def _stats_on() -> bool:
    return _STATS_ENV.get()


_stats_calls = 0


def maybe_log_stats(rows: int) -> None:
    """Report the accumulated plan/forward cost once per extend step."""
    global _stats_calls
    _stats_calls += 1
    if _stats_calls % 12:
        return
    logger.info(
        "SM70 QSA page4: %d layer calls, %d rows, plan %.1f ms, fwd %.1f ms",
        _P4_STATS["n"],
        _P4_STATS["rows"],
        _P4_STATS["plan"] * 1000.0,
        _P4_STATS["fwd"] * 1000.0,
    )
    reset_stats()


def log_stats(tag: str = "") -> None:
    logger.info("%s", report_stats(tag))


def reset_stats() -> None:
    _P4_STATS["plan"] = _P4_STATS["fwd"] = 0.0
    _P4_STATS["n"] = _P4_STATS["rows"] = 0


def report_stats(tag: str = "") -> str:
    n = _P4_STATS["n"]
    if not n:
        return f"{tag} page4 stats: no calls"
    return (
        f"{tag} page4 stats: calls={n} rows={_P4_STATS['rows']} "
        f"plan={_P4_STATS['plan'] * 1000:.1f}ms "
        f"fwd={_P4_STATS['fwd'] * 1000:.1f}ms "
        f"total={(_P4_STATS['plan'] + _P4_STATS['fwd']) * 1000:.1f}ms"
    )


def page4_enabled() -> bool:
    from sglang.srt import environ

    return bool(environ.envs.SGLANG_SM70_QSA_PAGE4.get())


@functools.cache
def _load_op():
    """Return flash_attn_v100_cuda when it exposes a usable page4 build."""
    try:
        from flash_attn_v100.flash_attn_interface import flash_attn_v100_cuda
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("SM70 QSA page4: flash_attn_v100 unavailable (%s)", exc)
        return None
    cuda = flash_attn_v100_cuda
    for attr in ("grouped_sparse_page4_fwd", "grouped_sparse_page4_plan_fwd"):
        if not hasattr(cuda, attr):
            logger.warning("SM70 QSA page4: %s missing from flash_attn_v100", attr)
            return None
    try:
        abi = int(cuda.grouped_sparse_page4_abi_version())
    except Exception:
        abi = 0
    if abi < 2:
        # v1 only takes fp16 KV and has no scale arguments.
        logger.warning("SM70 QSA page4: ABI v%d is too old, need v2", abi)
        return None
    return cuda


def _device_supported(cuda, device: torch.device) -> bool:
    try:
        return bool(cuda.grouped_sparse_page4_device_supported(device.index or 0))
    except Exception as exc:  # pragma: no cover - environment dependent
        logger.warning("SM70 QSA page4: device probe failed (%s)", exc)
        return False


def page4_page_stride(k_cache: torch.Tensor, page_size: int = 0) -> int:
    """Microblocks per cache page.

    A rank-4 ``[blocks, page, heads, dim]`` cache carries the page stride in
    ``stride(0)``.  The QSA path flattens to ``[slots, heads, dim]`` first, so
    there the page size has to be supplied by the caller.
    """
    if page_size:
        return page_size // _PAGE4
    if k_cache.dim() == 4:
        return k_cache.stride(0) // (_PAGE4 * k_cache.stride(1))
    return 0


def physical_kv(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor):
    """Reinterpret a paged KV cache as ``[microblocks, 4, 1, head_dim]``.

    The cache arrives as ``[slots, kv_heads, head_dim]`` (already flattened by
    the QSA pool adapter) so consecutive token rows are ``stride(1)`` apart and
    one microblock covers ``4 * stride(1)`` elements.
    """
    head_dim = q.shape[2]
    token_stride = k_cache.stride(1)
    microblocks = k_cache.shape[0] // _PAGE4
    shape = (microblocks, _PAGE4, 1, head_dim)
    if token_stride == head_dim and k_cache.stride(0) == token_stride:
        # Dense rank-3 layout: one token row per slot, so consecutive
        # microblocks are contiguous and a plain view is legal.
        if k_cache.is_contiguous() and v_cache.is_contiguous():
            return k_cache.view(shape), v_cache.view(shape)
    strides = (_PAGE4 * token_stride, token_stride, head_dim, 1)
    return (
        k_cache.as_strided(shape, strides),
        v_cache.as_strided(shape, strides),
    )


def can_use_page4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    kv_cache_dtype: str,
    page_size: int = 0,
) -> bool:
    """Check every kernel contract cheaply; True only when a launch is safe."""
    if not q.is_cuda or q.dtype != torch.float16:
        return False
    if q.dim() != 3 or q.shape[2] != _HEAD_DIM:
        return False
    if q.shape[0] == 0 or q.shape[0] % _QUERIES_PER_GROUP:
        return False
    if topk_indices.dim() != 2 or topk_indices.shape[1] != _SELECTION_WIDTH:
        return False
    if topk_indices.shape[0] != q.shape[0]:
        return False
    if k_cache.dim() != 3 or v_cache.dim() != 3:
        return False
    if k_cache.shape != v_cache.shape:
        return False
    if k_cache.shape[1] != 1 or k_cache.shape[2] != _HEAD_DIM:
        return False
    if page4_page_stride(k_cache, page_size) <= 0:
        return False
    if kv_cache_dtype not in ("auto", "float16", "fp8", "fp8_e4m3", ""):
        return False
    return True


def page4_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    softmax_scale: float,
    kv_cache_dtype: str = "auto",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    page_size: int = 0,
    layers_key: int = 0,
) -> Optional[torch.Tensor]:
    """Run grouped page4 attention; None when the route is unusable."""
    global _page4_logged
    if not page4_enabled():
        return None
    cuda = _load_op()
    if cuda is None or not _device_supported(cuda, q.device):
        return None
    if not can_use_page4(
        q, k_cache, v_cache, topk_indices, kv_cache_dtype, page_size
    ):
        return None

    rows = q.shape[0]
    groups = rows // _QUERIES_PER_GROUP
    stride = page4_page_stride(k_cache, page_size)
    pages = k_cache.shape[0] // _PAGE4

    # The plan depends only on the batch geometry, never on the layer, so one
    # computation serves all full-attention layers of the same extend step.
    global _plan_cache
    # The entry is only reused while the extend step is the same one; the
    # caller passes a per-step token so a stale plan can never be picked up.
    if layers_key != _plan_cache.get("step"):
        _plan_cache.clear()
        _plan_cache["step"] = layers_key
    key = (rows,)
    cached = _plan_cache.get(key)
    if cached is None:
        grouped_pages = torch.empty(
            (groups, _OUTPUT_WIDTH), dtype=torch.int32, device=q.device
        )
        token_masks = torch.empty(
            (groups, _OUTPUT_WIDTH), dtype=torch.uint32, device=q.device
        )
        grouped_seq_lens = torch.empty(
            groups, dtype=torch.int32, device=q.device
        )
        _t0 = time.perf_counter() if _stats_on() else 0.0
        cuda.grouped_sparse_page4_plan_fwd(
            topk_indices.to(torch.int32),
            block_table.to(torch.int32),
            token_to_req.to(torch.int32),
            query_positions.to(torch.int64),
            sequence_lengths.to(torch.int32),
            grouped_pages,
            token_masks,
            grouped_seq_lens,
            stride * _PAGE4,   # page_size
            stride,            # microblocks per page
            pages,
        )
        # W12/W8: the planner pads each category to a multiple of eight with
        # (microblock 0, mask 0).  Forward still loads that page and sets P=0,
        # but 0 * NaN survives the P@V MMA when the cache holds non-finite
        # bytes, so repoint every padding slot at the group's first real
        # microblock.
        grouped_pages.copy_(
            torch.where(token_masks == 0, grouped_pages[:, :1], grouped_pages)
        )
        if _stats_on():
            torch.cuda.synchronize()
            _P4_STATS["plan"] += time.perf_counter() - _t0
        if len(_plan_cache) >= 8:
            _plan_cache.clear()
        _plan_cache[key] = (grouped_pages, token_masks, grouped_seq_lens)
    else:
        grouped_pages, token_masks, grouped_seq_lens = cached

    lse = torch.empty((rows, q.shape[1]), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    physical_k, physical_v = physical_kv(q, k_cache, v_cache)
    dtype_arg = "fp8_e4m3" if kv_cache_dtype in ("fp8", "fp8_e4m3") else "auto"
    track = _stats_on()
    _t1 = time.perf_counter() if track else 0.0
    cuda.grouped_sparse_page4_fwd(
        q.contiguous(),
        physical_k,
        physical_v,
        out,
        grouped_pages,
        token_masks,
        grouped_seq_lens,
        lse,
        float(softmax_scale),
        dtype_arg,
        float(k_scale),
        float(v_scale),
    )
    if track:
        torch.cuda.synchronize()
        _P4_STATS["fwd"] += time.perf_counter() - _t1
        _P4_STATS["n"] += 1
        _P4_STATS["rows"] += rows
        global _stats_logged
        if not _stats_logged:
            logger.info("SM70 QSA page4 timing enabled; will report totals.")
            _stats_logged = True
    if not _page4_logged:
        logger.info(
            "SM70 QSA prefill: using grouped Page4 tensor-core route "
            "(rows=%d, groups=%d, %d microblocks/page).",
            rows,
            groups,
            stride,
        )
        _page4_logged = True
    return out

def block_table_from_req_to_token(
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    max_pages: int,
    page_size: int,
) -> torch.Tensor:
    """Derive the page table the planner expects from sglang's slot table.

    ``req_to_token[req, pos]`` is the KV slot holding position ``pos``.  The
    planner instead wants ``block_table[req, page]`` = physical page id, so
    probe the first slot of every page and divide.  Unallocated tail pages
    keep page id 0; the planner never reads them because the resolver stops
    at ``sequence_lengths``.
    """
    rows = req_indices.shape[0]
    pos = torch.arange(max_pages, device=req_to_token.device) * page_size
    slots = req_to_token[req_indices.long()][:, pos]
    return (slots // page_size).to(torch.int32)


def token_to_req_from_extend(
    extend_lens: torch.Tensor, num_rows: int
) -> torch.Tensor:
    """Map each query row to its request index inside the extend batch."""
    return torch.repeat_interleave(
        torch.arange(extend_lens.shape[0], device=extend_lens.device), extend_lens
    )[:num_rows].to(torch.int32)
