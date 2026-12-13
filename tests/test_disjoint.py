import numpy as np
import pytest

from uf import DisjointSet, single_linkage


def test_union_and_find_basics():
    dsu = DisjointSet(5)
    assert dsu.components == 5
    assert dsu.union(0, 1) is True
    assert dsu.union(1, 2) is True
    assert dsu.union(0, 2) is False
    assert dsu.connected(0, 2)
    assert not dsu.connected(0, 3)
    assert dsu.components == 3


def test_groups_and_labels():
    dsu = DisjointSet(6)
    dsu.union(0, 3)
    dsu.union(1, 4)
    dsu.union(4, 5)
    groups = dsu.groups()
    assert sorted(sorted(g) for g in groups.values()) == [[0, 3], [1, 4, 5], [2]]
    labels = dsu.labels()
    assert labels[0] == labels[3]
    assert labels[1] == labels[4] == labels[5]
    assert len(set(labels)) == 3


def test_union_by_size_keeps_trees_shallow():
    dsu = DisjointSet(8)
    for i in range(1, 8):
        dsu.union(0, i)
    assert dsu.components == 1
    assert dsu.size[dsu.find(0)] == 8


def test_single_linkage_on_two_well_separated_blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.1, size=(20, 2))
    b = rng.normal(5.0, 0.1, size=(20, 2))
    labels, joined = single_linkage(np.vstack([a, b]), threshold=0.5)
    assert len(set(labels[:20])) == 1
    assert len(set(labels[20:])) == 1
    assert labels[0] != labels[20]
    assert joined == 38


def test_threshold_controls_the_number_of_clusters():
    points = np.array([[0.0], [0.4], [1.0], [1.6], [5.0]])
    tight, _ = single_linkage(points, threshold=0.3)
    loose, _ = single_linkage(points, threshold=0.7)
    assert len(set(tight)) == 5
    assert len(set(loose)) == 2


def test_empty_and_single_point_inputs():
    assert single_linkage(np.zeros((0, 2)), 1.0) == ([], 0)
    assert single_linkage(np.zeros((1, 2)), 1.0) == ([0], 0)


def test_validation():
    with pytest.raises(ValueError):
        DisjointSet(-1)
    with pytest.raises(IndexError):
        DisjointSet(2).find(5)
    with pytest.raises(ValueError):
        single_linkage(np.zeros(3), 1.0)
    with pytest.raises(ValueError):
        single_linkage(np.zeros((3, 2)), -1.0)
