"""
Which of two boxes a query box overlaps, and which box is nearest a point.
"""

import numpy as np

import trimkit

# two 2D boxes, each its lowest then its highest corner, built into a tree once
tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
overlapping = tree.intersection(np.array([0.5, 0.5, 2.5, 2.5]))
# a point is a box with no size
nearest, distances = tree.nearest(np.array([3.5, 3.0, 3.5, 3.0]))
print(f"overlapping {overlapping.tolist()}, nearest {nearest[0]} at {distances[0]}")
