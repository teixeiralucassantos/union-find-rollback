import copy
import random

import pytest

from union_find_rollback import UnionFindRollback


class _NaiveReference:
    def __init__(self, n):
        self.groups = [{i} for i in range(n)]

    def _find_group(self, x):
        for group in self.groups:
            if x in group:
                return group
        return None

    def connected(self, x, y):
        return self._find_group(x) is self._find_group(y)

    def union(self, x, y):
        group_x, group_y = self._find_group(x), self._find_group(y)
        if group_x is group_y:
            return False
        group_x |= group_y
        self.groups.remove(group_y)
        return True

    def snapshot(self):
        return copy.deepcopy(self.groups)

    def restore(self, snapshot):
        self.groups = copy.deepcopy(snapshot)


class TestUnionFindRollback:
    def test_elements_start_in_their_own_component(self):
        uf = UnionFindRollback(3)
        assert not uf.connected(0, 1)
        assert uf.connected(0, 0)

    def test_a_union_merges_two_components(self):
        uf = UnionFindRollback(3)
        assert uf.union(0, 1) is True
        assert uf.connected(0, 1)

    def test_unioning_an_already_connected_pair_returns_false(self):
        uf = UnionFindRollback(3)
        uf.union(0, 1)
        assert uf.union(0, 1) is False

    def test_union_is_transitive(self):
        uf = UnionFindRollback(3)
        uf.union(0, 1)
        uf.union(1, 2)
        assert uf.connected(0, 2)

    def test_rollback_undoes_unions_back_to_the_checkpoint(self):
        uf = UnionFindRollback(4)
        uf.union(0, 1)
        checkpoint = uf.checkpoint()
        uf.union(1, 2)
        uf.union(2, 3)
        assert uf.connected(0, 3)

        uf.rollback(checkpoint)
        assert uf.connected(0, 1)
        assert not uf.connected(1, 2)
        assert not uf.connected(0, 3)

    def test_rolling_back_to_the_very_start_undoes_everything(self):
        uf = UnionFindRollback(4)
        checkpoint = uf.checkpoint()
        uf.union(0, 1)
        uf.union(2, 3)
        uf.rollback(checkpoint)
        assert uf.component_count() == 4

    def test_rollback_rejects_a_checkpoint_ahead_of_the_current_state(self):
        uf = UnionFindRollback(3)
        with pytest.raises(ValueError):
            uf.rollback(100)

    def test_nested_checkpoints_roll_back_independently(self):
        uf = UnionFindRollback(5)
        cp1 = uf.checkpoint()
        uf.union(0, 1)
        cp2 = uf.checkpoint()
        uf.union(2, 3)
        uf.union(3, 4)

        uf.rollback(cp2)
        assert uf.connected(0, 1)
        assert not uf.connected(2, 3)

        uf.rollback(cp1)
        assert not uf.connected(0, 1)


class TestRandomStressAgainstNaiveReference:
    def test_many_random_operation_sequences_match_a_naive_reference(self):
        """The core correctness property: union, connected, and
        rollback must all behave exactly like a naive reference
        that tracks explicit component sets and deep-copies them
        at each checkpoint, across many random sequences mixing
        unions, checkpoints, and rollbacks - this is exactly what
        would catch a bug in the undo-stack bookkeeping (rank not
        restored correctly, or a union recorded that shouldn't
        have been undone)."""
        rng = random.Random(1)
        for _ in range(50):
            n = rng.randint(2, 15)
            uf = UnionFindRollback(n)
            reference = _NaiveReference(n)
            checkpoints = []

            for _ in range(100):
                action = rng.choice(["union", "checkpoint", "rollback", "connected"])
                if action == "union":
                    x, y = rng.randint(0, n - 1), rng.randint(0, n - 1)
                    assert uf.union(x, y) == reference.union(x, y)
                elif action == "checkpoint":
                    checkpoints.append((uf.checkpoint(), reference.snapshot()))
                elif action == "rollback" and checkpoints:
                    cp, snapshot = checkpoints.pop()
                    uf.rollback(cp)
                    reference.restore(snapshot)
                else:
                    x, y = rng.randint(0, n - 1), rng.randint(0, n - 1)
                    assert uf.connected(x, y) == reference.connected(x, y)

            for i in range(n):
                for j in range(n):
                    assert uf.connected(i, j) == reference.connected(i, j)
