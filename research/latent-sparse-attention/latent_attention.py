"""Flat semantic bucket reference for causal GQA. Tensors have layout [time, heads, width].
The original K/V remain untouched. One index list is shared by all query heads.
This correctness implementation uses CPU Ward merges and ordinary PyTorch kernels.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Budget:
    block: int = 32
    pool: int = 2
    buckets: int = 4
    distant: int = 24
    sinks: int = 2

    def __post_init__(self):
        if (
            self.block < 1
            or self.pool < 1
            or self.block % self.pool
            or not 1 <= self.buckets <= self.block // self.pool
            or min(self.distant, self.sinks) < 0
        ):
            raise ValueError("invalid attention budget")


class Indexer(nn.Module):
    def __init__(self, q_heads, kv_heads, width, rank):
        super().__init__()
        if q_heads % kv_heads or min(q_heads, kv_heads, width, rank) < 1:
            raise ValueError("invalid grouped-query dimensions")
        self.kv_heads = kv_heads
        self.wq = nn.Linear(kv_heads * width, rank, bias=False)
        self.wk = nn.Linear(kv_heads * width, rank, bias=False)

    def queries(self, q):
        grouped = q.reshape(len(q), self.kv_heads, -1, q.shape[-1]).mean(2)
        return F.normalize(self.wq(grouped.flatten(1).float()), dim=-1)

    def keys(self, k):
        return F.normalize(self.wk(k.flatten(1).float()), dim=-1)


def teacher_scores(q, k):
    """Per-head logits, explicitly sharing keys inside every GQA group."""
    n, h, d = q.shape
    if h % k.shape[1] or d != k.shape[-1]:
        raise ValueError("incompatible q and k")
    grouped = q.reshape(n, k.shape[1], h // k.shape[1], d)
    return (
        torch.einsum("ngrd,tgd->ngrt", grouped.float(), k.float()) / math.sqrt(d)
    ).reshape(n, h, len(k))


def teacher_distribution(q, k, positions):
    scores = teacher_scores(q, k)
    forbidden = torch.arange(len(k), device=k.device)[None, :] > positions[:, None]
    return scores.masked_fill(forbidden[:, None, :], -torch.inf).softmax(-1).mean(1)


def distillation_loss(indexer, q, k, positions, temperature=12.0):
    with torch.no_grad():
        target = teacher_distribution(q, k, positions)
    logits = temperature * (indexer.queries(q) @ indexer.keys(k).T)
    forbidden = torch.arange(len(k), device=k.device)[None, :] > positions[:, None]
    logprob = logits.masked_fill(forbidden, -torch.inf).log_softmax(-1)
    return -(target * logprob.masked_fill(forbidden, 0)).sum(-1).mean()


def _ward(z, offset, budget):
    pools = z.detach().float().cpu().numpy().reshape(-1, budget.pool, z.shape[-1])
    sizes = np.full(len(pools), budget.pool, dtype=np.float64)
    centers = pools.mean(axis=1, dtype=np.float64)
    members = [
        list(range(offset + i * budget.pool, offset + (i + 1) * budget.pool))
        for i in range(len(pools))
    ]
    while len(members) > budget.buckets:
        delta = centers[:, None, :] - centers[None, :, :]
        cost = (
            np.square(delta).sum(-1)
            * (sizes[:, None] * sizes[None, :])
            / (sizes[:, None] + sizes[None, :])
        )
        cost[np.tril_indices(len(sizes))] = np.inf
        a, b = np.unravel_index(cost.argmin(), cost.shape)
        centers[a] = (centers[a] * sizes[a] + centers[b] * sizes[b]) / (
            sizes[a] + sizes[b]
        )
        sizes[a] += sizes[b]
        members[a].extend(members[b])
        del members[b]
        centers, sizes = np.delete(centers, b, axis=0), np.delete(sizes, b)
    vectors = F.normalize(
        torch.as_tensor(centers, dtype=z.dtype, device=z.device), dim=-1
    )
    return vectors, [tuple(sorted(group)) for group in members]


class BucketCache:
    """Append-only index for one sequence with frozen projections. The open block is local."""

    def __init__(self, indexer, budget):
        self.indexer, self.budget = indexer, budget
        self.pending, self.centers, self.members = None, None, []
        self.length = 0

    @torch.no_grad()
    def append(self, keys):
        if not len(keys):
            return
        z = self.indexer.keys(keys)
        pending = z if self.pending is None else torch.cat((self.pending, z), dim=0)
        offset = self.length - (0 if self.pending is None else len(self.pending))
        ready = len(pending) // self.budget.block
        new = []
        for j in range(ready):
            start = j * self.budget.block
            centers, members = _ward(
                pending[start : start + self.budget.block], offset + start, self.budget
            )
            new.append(centers)
            self.members.extend(members)
        if new:
            self.centers = torch.cat(
                ([self.centers] if self.centers is not None else []) + new
            )
        self.pending = pending[ready * self.budget.block :].clone()
        self.length += len(keys)

    @torch.no_grad()
    def indices(self, query, position):
        if not 0 <= position < self.length:
            raise ValueError("query outside appended sequence")
        b = self.budget
        first_local = max(0, position - b.block + 1)
        sinks = range(min(b.sinks, first_local))
        candidates = set(sinks)
        candidates.update(range(first_local, position + 1))
        eligible = (position // b.block) * b.buckets
        if eligible and b.distant and first_local > len(sinks):
            scores = (
                self.centers[:eligible] @ self.indexer.queries(query.unsqueeze(0))[0]
            )
            added = 0
            for bucket in torch.argsort(scores, descending=True, stable=True).tolist():
                for key in self.members[bucket]:
                    if len(sinks) <= key < first_local:
                        candidates.add(key)
                        added += 1
                        if added == b.distant:
                            break
                if added == b.distant:
                    break
        return torch.tensor(sorted(candidates), dtype=torch.long, device=query.device)


def indexed_attention(q, k, v, indices):
    """Evaluate the original attention logits and values only on each selected set."""
    if len(q) != len(indices):
        raise ValueError("one index set per query")
    rows = []
    for row, ids in zip(q, indices):
        probs = teacher_scores(row.unsqueeze(0), k.index_select(0, ids))[0].softmax(-1)
        values = v.index_select(0, ids)
        weights = probs.reshape(values.shape[1], -1, len(ids))
        rows.append(torch.einsum("grt,tgd->grd", weights, values.float()).flatten(0, 1))
    return torch.stack(rows)


def dense_attention(q, k, v, positions):
    """Fused reference, allowing rows from anywhere in the prefix."""
    qh, kh, vh = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    mask = torch.arange(len(k), device=k.device)[None, :] <= positions[:, None]
    return F.scaled_dot_product_attention(
        qh, kh, vh, attn_mask=mask, enable_gqa=qh.shape[1] != kh.shape[1]
    )[0].transpose(0, 1)
