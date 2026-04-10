"""
A* path planner on the occupancy grid.
Supports battery-weighted cost so low-battery robots prefer shorter routes.
"""

import heapq
import math
from collections import deque

import numpy as np

from occupancy_grid import (
    build_occupancy_grid, world_to_grid, grid_to_world, GRID_SIZE
)

# 8-directional movement costs
_MOVES = [
    (-1,  0, 1.0),
    ( 1,  0, 1.0),
    ( 0, -1, 1.0),
    ( 0,  1, 1.0),
    (-1, -1, 1.414),
    (-1,  1, 1.414),
    ( 1, -1, 1.414),
    ( 1,  1, 1.414),
]


def _heuristic(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _nearest_free(cell, grid):
    """BFS to find the nearest non-occupied cell (used when start/goal is inside obstacle)."""
    visited = set()
    queue = deque([cell])
    while queue:
        c = queue.popleft()
        if c in visited:
            continue
        visited.add(c)
        if not grid[c]:
            return c
        for dr, dc, _ in _MOVES:
            n = (c[0] + dr, c[1] + dc)
            if 0 <= n[0] < GRID_SIZE and 0 <= n[1] < GRID_SIZE:
                queue.append(n)
    return None


def astar(start_world, goal_world, grid, battery_factor=1.0):
    """
    Find a collision-free path from start to goal in world (x, z) coordinates.

    battery_factor: 1.0 = neutral; >1.0 increases move cost, biasing the planner
                    toward shorter (battery-saving) paths at the cost of safety margin.

    Returns a list of (x, z) waypoints from start to goal, or None if unreachable.
    """
    start = world_to_grid(*start_world)
    goal  = world_to_grid(*goal_world)

    # Push start/goal out of obstacles if needed
    if grid[start]:
        start = _nearest_free(start, grid)
    if grid[goal]:
        goal = _nearest_free(goal, grid)
    if start is None or goal is None:
        return None

    if start == goal:
        return [goal_world]

    open_heap = []
    heapq.heappush(open_heap, (0.0, start))
    came_from = {}
    g = {start: 0.0}

    while open_heap:
        f_cur, cur = heapq.heappop(open_heap)

        if cur == goal:
            path = []
            while cur in came_from:
                path.append(grid_to_world(*cur))
                cur = came_from[cur]
            path.reverse()
            # Replace final waypoint with exact goal to avoid rounding
            if path:
                path[-1] = goal_world
            else:
                path = [goal_world]
            return _simplify(path)

        for dr, dc, base_cost in _MOVES:
            nb = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nb[0] < GRID_SIZE and 0 <= nb[1] < GRID_SIZE):
                continue
            if grid[nb]:
                continue
            tentative_g = g[cur] + base_cost * battery_factor
            if nb not in g or tentative_g < g[nb]:
                came_from[nb] = cur
                g[nb] = tentative_g
                heapq.heappush(open_heap, (tentative_g + _heuristic(nb, goal), nb))

    return None   # no path


def _simplify(path, tol=0.12):
    """Remove collinear waypoints within tolerance to reduce navigation complexity."""
    if len(path) <= 2:
        return path
    result = [path[0]]
    for i in range(1, len(path) - 1):
        d = _point_line_dist(path[i], result[-1], path[i + 1])
        if d > tol:
            result.append(path[i])
    result.append(path[-1])
    return result


def _point_line_dist(pt, a, b):
    px, pz = pt
    ax, az = a
    bx, bz = b
    dx, dz = bx - ax, bz - az
    if dx == 0 and dz == 0:
        return math.sqrt((px - ax) ** 2 + (pz - az) ** 2)
    t = max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / (dx * dx + dz * dz)))
    return math.sqrt((px - ax - t * dx) ** 2 + (pz - az - t * dz) ** 2)


def path_length(path):
    """Total Euclidean length of a waypoint list."""
    total = 0.0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dz = path[i + 1][1] - path[i][1]
        total += math.sqrt(dx * dx + dz * dz)
    return total
