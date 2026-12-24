# union-find-rollback

Union-find with rollback - built entirely from scratch -
supporting `union`, `find`, and `connected` like an ordinary
disjoint-set structure, plus `rollback(checkpoint)` to undo every
union performed since a given checkpoint, in O(1) amortized per
undone union.

## Decisions worth knowing

- **No path compression, deliberately**: path compression is what
  makes plain union-find nearly O(1) per operation, but it makes
  rollback expensive - a single `find` call can silently rewrite
  many parent pointers, and undoing it would mean remembering
  every one. Union by rank alone already bounds every `find` at
  O(log n), while keeping each `union`'s structural change confined
  to exactly one parent pointer and (possibly) one rank bump.
- **An undo stack** records, for every union that actually merged
  two components, which node's parent changed and whether its
  partner's rank was bumped. `rollback(checkpoint)` pops and
  reverses entries until the stack's length matches a size
  recorded earlier by `checkpoint()`.
- **This pattern is exactly what offline algorithms need**: a
  classic use is processing a timeline of edges that come and go
  (segment-tree-over-time for dynamic connectivity, or any
  recursive divide-and-conquer over time where unions must
  sometimes be undone when backtracking).

## Usage

```python
from union_find_rollback import UnionFindRollback

uf = UnionFindRollback(5)
uf.union(0, 1)
checkpoint = uf.checkpoint()
uf.union(2, 3)
uf.connected(2, 3)   # True

uf.rollback(checkpoint)
uf.connected(2, 3)   # False - undone
uf.connected(0, 1)   # True - unaffected, committed before the checkpoint
```

## Tests

`pytest` (9 tests) plus an end-to-end demo: an offline dynamic-
connectivity scenario (permanent and temporary connections, the
temporary ones rolled back once their time window ends), nested
checkpoints rolling back independently, and 300 random operations
(mixing unions, checkpoints, and rollbacks) matched against a
naive reference that deep-copies explicit component sets.

- `test_many_random_operation_sequences_match_a_naive_reference`
  is the strongest available correctness check - confirming union,
  connected, and rollback all behave exactly like the naive
  reference across many random sequences, which is exactly what
  would catch a bug in the undo-stack bookkeeping (rank not
  restored correctly, or a union recorded that shouldn't have
  been undone).

## Known limitations

- Without path compression, `find` is O(log n) rather than the
  near-O(1) amortized bound plain union-find (with both
  optimizations) achieves - the tradeoff this project makes
  explicitly to keep rollback cheap.
- `rollback` only accepts a checkpoint at or behind the current
  state; it cannot "redo" forward past where it has already rolled
  back to.
