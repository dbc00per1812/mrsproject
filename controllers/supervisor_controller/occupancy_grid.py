"""
Occupancy grid for the 5x5m disaster relief world.
Encodes obstacle positions from the .wbt scene for A* path planning.
"""

import numpy as np

WORLD_SIZE = 5.0        # metres (arena is -2.5 to +2.5 in X and Z)
RESOLUTION = 0.1        # metres per cell
GRID_SIZE = int(WORLD_SIZE / RESOLUTION)   # 50 x 50

ROBOT_RADIUS = 0.037    # E-puck radius ~3.7 cm
INFLATION = ROBOT_RADIUS + 0.06            # safety margin

# Each entry: (centre_x, centre_z, half_width_x, half_width_z)
# Values taken directly from the .wbt obstacle translations and sizes.
OBSTACLES = [
    (-1.5,  1.5,  0.250, 0.050),   # rubble_nw_1
    (-1.3,  1.7,  0.050, 0.200),   # rubble_nw_2
    (-1.7,  1.3,  0.150, 0.050),   # rubble_nw_3
    ( 1.5,  1.5,  0.050, 0.300),   # rubble_ne_1
    ( 1.8,  1.2,  0.200, 0.050),   # rubble_ne_2
    ( 0.0,  0.5,  0.500, 0.050),   # wall_center_1
    ( 0.6,  0.0,  0.050, 0.400),   # wall_center_2
    ( 1.5, -1.5,  0.300, 0.050),   # rubble_se_1
    ( 1.2, -1.8,  0.050, 0.200),   # rubble_se_2
    (-1.5, -1.5,  0.150, 0.150),   # rubble_sw_1
    (-1.8, -1.2,  0.050, 0.250),   # rubble_sw_2
    (-0.5, -0.8,  0.075, 0.075),   # debris_1
    ( 0.8,  0.9,  0.100, 0.050),   # debris_2
]


def world_to_grid(x: float, z: float):
    """Return (row, col) grid indices for world position (x, z)."""
    col = int((x + WORLD_SIZE / 2) / RESOLUTION)
    row = int((z + WORLD_SIZE / 2) / RESOLUTION)
    col = max(0, min(GRID_SIZE - 1, col))
    row = max(0, min(GRID_SIZE - 1, row))
    return row, col


def grid_to_world(row: int, col: int):
    """Return world (x, z) centre of a grid cell."""
    x = col * RESOLUTION - WORLD_SIZE / 2 + RESOLUTION / 2
    z = row * RESOLUTION - WORLD_SIZE / 2 + RESOLUTION / 2
    return x, z


def build_occupancy_grid() -> np.ndarray:
    """
    Build a boolean 50x50 numpy grid.
    True  = occupied (obstacle or inflated margin).
    False = free.
    """
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)

    for (cx, cz, hw, hd) in OBSTACLES:
        x_min, x_max = cx - hw - INFLATION, cx + hw + INFLATION
        z_min, z_max = cz - hd - INFLATION, cz + hd + INFLATION

        c_min = max(0, int((x_min + WORLD_SIZE / 2) / RESOLUTION))
        c_max = min(GRID_SIZE - 1, int((x_max + WORLD_SIZE / 2) / RESOLUTION))
        r_min = max(0, int((z_min + WORLD_SIZE / 2) / RESOLUTION))
        r_max = min(GRID_SIZE - 1, int((z_max + WORLD_SIZE / 2) / RESOLUTION))

        grid[r_min:r_max + 1, c_min:c_max + 1] = True

    # Arena walls (1-cell border = 10 cm thick)
    grid[0, :] = True
    grid[-1, :] = True
    grid[:, 0] = True
    grid[:, -1] = True

    return grid
