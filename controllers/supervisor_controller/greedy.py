"""
Week 2: Greedy task allocation baseline.

Algorithm: iterate over unassigned tasks sorted by priority (high first).
For each task, assign the nearest available robot that can reach it.
"""

from astar import astar, path_length


def battery_factor(battery_pct):
    """
    Scalar that inflates A* move cost when battery is low.
    Higher value = planner prefers shorter routes to conserve energy.
    """
    ratio = battery_pct / 100.0
    if ratio > 0.5:
        return 1.0
    if ratio > 0.3:
        return 1.5
    return 2.5


def greedy_assign(robots: dict, tasks: list, grid) -> dict:
    """
    Greedy allocation.

    Parameters
    ----------
    robots : {name: {'pos': (x,z), 'battery': float, 'available': bool}}
    tasks  : [{'id': str, 'pos': (x,z), 'priority': int, 'status': str}]
    grid   : occupancy grid (numpy bool array)

    Returns
    -------
    {task_id: robot_name}  — one task per robot.
    """
    assignment = {}
    available = {n: r for n, r in robots.items() if r['available']}

    # Sort tasks: priority descending, then id for determinism
    pending = sorted(
        [t for t in tasks if t['status'] == 'unassigned'],
        key=lambda t: (-t['priority'], t['id']),
    )

    for task in pending:
        if not available:
            break

        best_robot = None
        best_cost = float('inf')

        for name, robot in available.items():
            bf = battery_factor(robot['battery'])
            path = astar(robot['pos'], task['pos'], grid, battery_factor=bf)
            if path is None:
                continue
            cost = path_length(path)
            if cost < best_cost:
                best_cost = cost
                best_robot = name

        if best_robot is not None:
            assignment[task['id']] = best_robot
            del available[best_robot]

    return assignment
