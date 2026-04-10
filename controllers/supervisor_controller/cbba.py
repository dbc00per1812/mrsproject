"""
Week 3: Consensus-Based Bundle Algorithm (CBBA).

Each robot independently bids on tasks based on expected reward
(priority / travel cost). Robots share bids and iteratively reach
consensus on who wins each task, without a central bottleneck.

Reference: Choi et al., "Consensus-Based Decentralized Auctions for
Robust Task Allocation", IEEE T-RO 2009.
"""

from astar import astar, path_length

MAX_BUNDLE = 1          # tasks per robot (extend to 2+ for multi-task bundles)
MAX_ITERATIONS = 15     # consensus iterations


def battery_factor(battery_pct):
    ratio = battery_pct / 100.0
    if ratio > 0.5:
        return 1.0
    if ratio > 0.3:
        return 1.5
    return 2.5


def _score(robot, task, grid):
    """
    Bid value for (robot, task) pair.
    Higher score = robot wants this task more.
    Returns 0.0 if unreachable.
    """
    bf = battery_factor(robot['battery'])
    path = astar(robot['pos'], task['pos'], grid, battery_factor=bf)
    if path is None:
        return 0.0
    cost = path_length(path)
    return task['priority'] * 10.0 / (cost + 0.01)


def cbba_assign(robots: dict, tasks: list, grid) -> dict:
    """
    CBBA allocation.

    Parameters
    ----------
    robots : {name: {'pos': (x,z), 'battery': float, 'available': bool}}
    tasks  : [{'id': str, 'pos': (x,z), 'priority': int, 'status': str}]
    grid   : occupancy grid

    Returns
    -------
    {task_id: robot_name}
    """
    available = [n for n, r in robots.items() if r['available']]
    pending   = [t for t in tasks if t['status'] == 'unassigned']

    if not available or not pending:
        return {}

    task_ids = [t['id'] for t in pending]
    task_map = {t['id']: t for t in pending}

    # Pre-compute scores so A* is only run once per (robot, task) pair
    scores = {}
    for rname in available:
        scores[rname] = {}
        for t in pending:
            scores[rname][t['id']] = _score(robots[rname], t, grid)

    # Winning bid value  y[robot][task]
    # Winning robot name z[robot][task]
    y = {r: {tid: 0.0  for tid in task_ids} for r in available}
    z = {r: {tid: None for tid in task_ids} for r in available}

    # Each robot's current bundle (ordered list of won task ids)
    bundles = {r: [] for r in available}

    for _ in range(MAX_ITERATIONS):
        changed = False

        # --- Phase 1: Bundle building ---
        for rname in available:
            if len(bundles[rname]) >= MAX_BUNDLE:
                continue
            best_tid   = None
            best_score = 0.0
            for tid in task_ids:
                if tid in bundles[rname]:
                    continue
                sc = scores[rname][tid]
                # Only bid if we can beat the current winner and ourselves
                if sc > y[rname][tid] and sc > best_score:
                    best_score = sc
                    best_tid   = tid

            if best_tid is not None:
                bundles[rname].append(best_tid)
                if best_score > y[rname][best_tid]:
                    y[rname][best_tid] = best_score
                    z[rname][best_tid] = rname
                    changed = True

        # --- Phase 2: Consensus (broadcast) ---
        for rname in available:
            for tid in task_ids:
                for other in available:
                    if other == rname:
                        continue
                    if y[other][tid] > y[rname][tid]:
                        y[rname][tid] = y[other][tid]
                        z[rname][tid] = z[other][tid]
                        changed = True

        # --- Phase 3: Conflict removal ---
        for rname in available:
            lost = [tid for tid in bundles[rname] if z[rname][tid] != rname]
            for tid in lost:
                bundles[rname].remove(tid)
                changed = True

        if not changed:
            break

    # Build final assignment from consensus state
    assignment = {}
    allocated_robots = set()

    # Prioritise by bid value so highest-value matches are assigned first
    candidates = []
    for tid in task_ids:
        for rname in available:
            if z[rname][tid] == rname and y[rname][tid] > 0:
                candidates.append((y[rname][tid], tid, rname))
    candidates.sort(reverse=True)

    assigned_tasks = set()
    for _, tid, rname in candidates:
        if tid in assigned_tasks or rname in allocated_robots:
            continue
        assignment[tid] = rname
        assigned_tasks.add(tid)
        allocated_robots.add(rname)

    return assignment
