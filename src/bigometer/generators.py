"""Distribution-tagged input generators for common algorithm benchmarks."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class BinaryTreeNode:
    """Lightweight binary tree node for tree traversal benchmarks."""

    val: int
    left: BinaryTreeNode | None = None
    right: BinaryTreeNode | None = None


def int_list(n: int, low: int = 0, high: int = 10_000, seed: int = 42) -> list[int]:
    """[random] Generate a list of n pseudo-random integers."""
    rng = random.Random(seed + n)
    return [rng.randint(low, high) for _ in range(n)]


def sorted_int_list(n: int) -> list[int]:
    """[sorted / best-or-worst case] Generate [0, 1, ..., n - 1]."""
    return list(range(n))


def reversed_int_list(n: int) -> list[int]:
    """[reversed / worst-case] Generate [n, n - 1, ..., 1]."""
    return list(range(n, 0, -1))


def nearly_sorted_int_list(n: int, swaps_fraction: float = 0.05, seed: int = 42) -> list[int]:
    """[nearly_sorted] Sorted list with a small fraction of random element swaps."""
    arr = list(range(n))
    if n < 2:
        return arr
    rng = random.Random(seed + n)
    swaps = max(1, int(n * swaps_fraction))
    for _ in range(swaps):
        i = rng.randrange(n)
        j = rng.randrange(n)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def random_string(n: int, seed: int = 42) -> str:
    """[random] Generate a lowercase ASCII string of length n."""
    rng = random.Random(seed + n)
    return "".join(rng.choices(string.ascii_lowercase, k=n))


def word_list(n: int, word_len: int = 5, seed: int = 42) -> list[str]:
    """[random] Generate n lowercase words of fixed length `word_len`."""
    rng = random.Random(seed + n)
    letters = string.ascii_lowercase
    return ["".join(rng.choices(letters, k=word_len)) for _ in range(n)]


def matrix(n: int, seed: int = 42) -> list[list[int]]:
    """[random] Generate an n x n integer matrix (note: total cells = n^2)."""
    rng = random.Random(seed + n)
    return [[rng.randint(0, 100) for _ in range(n)] for _ in range(n)]


def graph_adj_list(n: int, avg_degree: int = 3, seed: int = 42) -> dict[int, list[int]]:
    """[random] Generate a sparse directed graph adjacency list with n vertices."""
    rng = random.Random(seed + n)
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    if n <= 1:
        return adj
    for u in range(n):
        k = min(avg_degree, n - 1)
        adj[u] = rng.sample([v for v in range(n) if v != u] if n <= 64 else [rng.randrange(n) for _ in range(k)], k)
    return adj


def binary_tree(n: int) -> BinaryTreeNode | None:
    """[balanced] Generate a complete binary tree of n nodes."""
    if n <= 0:
        return None
    nodes = [BinaryTreeNode(val=i) for i in range(n)]
    # Iterate bottom-up so children are finalized before parents link to them.
    for i in range(n - 1, -1, -1):
        left_idx = 2 * i + 1
        right_idx = 2 * i + 2
        if left_idx < n:
            nodes[i] = BinaryTreeNode(
                val=nodes[i].val,
                left=nodes[left_idx],
                right=nodes[right_idx] if right_idx < n else None,
            )
    return nodes[0]


GENERATOR_REGISTRY: dict[str, Callable[[int], Any]] = {
    "int_list": int_list,
    "sorted_int_list": sorted_int_list,
    "reversed_int_list": reversed_int_list,
    "nearly_sorted_int_list": nearly_sorted_int_list,
    "random_string": random_string,
    "word_list": word_list,
    "matrix": matrix,
    "graph_adj_list": graph_adj_list,
    "binary_tree": binary_tree,
}
