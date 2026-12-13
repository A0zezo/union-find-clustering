# union-find-clustering

Union-find with union by size and path compression, used to do single-linkage clustering in one pass
over the pairs that are close enough. The demo measures purity against planted blobs and shows what
the threshold does.

## Layout

```
uf/disjoint.py       DisjointSet (find, union, groups, labels) and single_linkage
tests/test_disjoint.py 7 tests: merge semantics, labels, blob separation, threshold effects
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
  points  threshold  pairs joined  clusters   purity   time ms
     200        8.0           195         5    1.000       4.6
    1000        8.0           990        10    1.000      52.5
    5000        8.0          4980        20    1.000     738.2

path compression keeps finds cheap after a long chain of unions
  5000 finds after 4999 unions: 1.3 ms, 1 component

threshold sensitivity when the blobs overlap (spread 6, centres 0 to 100)
  threshold  clusters   purity
        4.0        34    1.000
        8.0         6    0.669
       12.0         1    0.167
       16.0         1    0.167
```

`python -m pytest -q`:

```
7 passed in 0.05s
```

## What the numbers say

- On blobs on a 40-unit grid with spread 2 and a threshold of 8, purity is 1.000 at 200, 1,000 and
  5,000 points, with the cluster count matching the planted blobs every time.
- Cost grows quadratically as single-linkage must: 4.6 ms for 200 points, 52.5 ms for 1,000, 738 ms
  for 5,000, with the same number of joined pairs each time (n - clusters).
- Path compression is doing its job: 5,000 finds after 4,999 unions take 1.3 ms, because each find
  flattens the chain it walks.
- The threshold is the whole model. On overlapping blobs (spread 6) a threshold of 4 gives 34
  clusters at purity 1.000, 8 gives 6 clusters at 0.669, and 12 or 16 collapse everything into one
  cluster at 0.167.

## Limits

- Single-linkage only, which chains: two well separated blobs joined by one pair of close points
  become one cluster.
- Pairwise distances are recomputed in numpy per row, so the pass is O(n^2) in time and memory per
  row; 5,000 points is already close to a second.
- No k-d tree, no spatial index, no incremental updates when a point arrives.
- Purity is measured against planted blobs, not against human labels.
