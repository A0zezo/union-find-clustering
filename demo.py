"""Union-find in a clustering pass: speed, and whether the clusters are right."""
import time
from collections import Counter

import numpy as np

from uf import DisjointSet, single_linkage


def blobs(count, per_blob, spread, seed=0, spacing=40.0):
    """Blobs on a square grid of centres, so the true clusters do not overlap by construction."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(count)))
    centres = np.array([[x * spacing, y * spacing]
                        for y in range(side) for x in range(side)][:count])
    points = np.vstack([c + rng.normal(0, spread, size=(per_blob, 2)) for c in centres])
    truth = np.repeat(np.arange(count), per_blob)
    return points, truth


def purity_of(labels, truth):
    total = 0
    for label in set(labels):
        members = [truth[i] for i, value in enumerate(labels) if value == label]
        total += Counter(members).most_common(1)[0][1]
    return total / len(labels)


print(f"{'points':>8}{'threshold':>11}{'pairs joined':>14}{'clusters':>10}{'purity':>9}{'time ms':>10}")
for count, per_blob in ((5, 40), (10, 100), (20, 250)):
    points, truth = blobs(count, per_blob, spread=2.0)
    t0 = time.perf_counter()
    labels, joined = single_linkage(points, threshold=8.0)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"{len(points):>8}{8.0:>11}{joined:>14}{len(set(labels)):>10}"
          f"{purity_of(labels, truth):>9.3f}{elapsed:>10.1f}")

print()
print("path compression keeps finds cheap after a long chain of unions")
dsu = DisjointSet(5000)
for i in range(1, 5000):
    dsu.union(0, i)
t0 = time.perf_counter()
for i in range(5000):
    dsu.find(i)
print(f"  5000 finds after 4999 unions: {(time.perf_counter() - t0) * 1000:.1f} ms, "
      f"{dsu.components} component")

print()
print("threshold sensitivity when the blobs overlap (spread 6, centres 0 to 100)")
points, truth = blobs(6, 120, spread=6.0)
print(f"{'threshold':>11}{'clusters':>10}{'purity':>9}")
for threshold in (4.0, 8.0, 12.0, 16.0):
    labels, _ = single_linkage(points, threshold=threshold)
    print(f"{threshold:>11}{len(set(labels)):>10}{purity_of(labels, truth):>9.3f}")
