"""Union-find with rollback - built from scratch - supporting
`union`, `find`, and `connected` like an ordinary disjoint-set
structure, plus `rollback(checkpoint)` to undo every union
performed after a given checkpoint, in O(1) amortized per undone
union.

## Why path compression is left out

Path compression (having `find` rewrite the parent pointers it
walks through) is what makes plain union-find nearly O(1) per
operation - but it makes rollback impossible to do cheaply: a
single `find` call can silently touch many nodes, and undoing it
would mean remembering every pointer it rewrote. This
implementation uses **union by rank only** (no path compression),
which already bounds every `find` at O(log n) and crucially keeps
every structural change caused by a `union` confined to exactly
one parent pointer and (possibly) one rank update - both easy to
record and undo.

## The undo stack

Every `union` call that actually merges two different components
pushes one entry onto an undo stack: which node's parent changed,
and whether its partner's rank was bumped. `rollback(checkpoint)`
pops and reverses entries until the stack's length returns to
`checkpoint` - a size recorded earlier by `checkpoint()`. This
pattern - checkpoint before a tentative change, rollback if it
doesn't pan out - is exactly what offline algorithms need when
processing union operations that must sometimes be undone (for
example, processing queries on a graph in an order where edges
come and go, or a segment-tree-over-time trick for dynamic
connectivity).
"""

from __future__ import annotations

__all__ = ["UnionFindRollback"]


class UnionFindRollback:
    """A disjoint-set structure over `n` elements (0 to `n - 1`),
    supporting rollback of unions via checkpoints."""

    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._rank = [0] * n
        self._undo_stack: list[tuple[int, bool]] = []

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            x = self._parent[x]
        return x

    def connected(self, x: int, y: int) -> bool:
        return self.find(x) == self.find(y)

    def union(self, x: int, y: int) -> bool:
        """Merges the components containing `x` and `y`. Returns
        False (and changes nothing) if they were already in the
        same component."""
        root_x, root_y = self.find(x), self.find(y)
        if root_x == root_y:
            return False

        if self._rank[root_x] < self._rank[root_y]:
            root_x, root_y = root_y, root_x

        rank_bumped = self._rank[root_x] == self._rank[root_y]
        self._parent[root_y] = root_x
        if rank_bumped:
            self._rank[root_x] += 1

        self._undo_stack.append((root_y, rank_bumped))
        return True

    def checkpoint(self) -> int:
        """Returns a token representing the current state, to be
        passed to `rollback` later."""
        return len(self._undo_stack)

    def rollback(self, checkpoint: int) -> None:
        """Undoes every union performed since `checkpoint`."""
        if checkpoint > len(self._undo_stack):
            raise ValueError("checkpoint is ahead of the current state")

        while len(self._undo_stack) > checkpoint:
            child_root, rank_was_bumped = self._undo_stack.pop()
            parent_root = self._parent[child_root]
            self._parent[child_root] = child_root
            if rank_was_bumped:
                self._rank[parent_root] -= 1

    def component_count(self) -> int:
        return sum(1 for i in range(len(self._parent)) if self.find(i) == i)
