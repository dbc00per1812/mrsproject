"""
Supervisor controller — multi-robot disaster relief simulation.
Implements Weeks 2-5 of the project plan:
  Week 2: Greedy allocation + A* waypoints
  Week 3: CBBA allocation + battery-weighted A*
  Week 4: Supervisor monitor, trigger-based reallocation
  Week 5: Metrics collection across both algorithms

Set environment variable ALLOCATION_ALGO=greedy (default) or cbba before
launching Webots to switch algorithms.
"""

import os
import sys
import json
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from controller import Supervisor

from occupancy_grid import build_occupancy_grid
from astar import astar, path_length
from greedy import greedy_assign, battery_factor as bf_greedy
from cbba import cbba_assign
from metrics import MetricsCollector

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
ALGORITHM          = os.environ.get('ALLOCATION_ALGO', 'greedy').lower()
SIM_DURATION       = 180.0      # seconds

BATTERY_MAX        = 100.0
BATTERY_DRAIN_PER_M = 3.0      # % per metre travelled
BATTERY_CRITICAL   = 20.0      # % → forced return to charger
CHARGE_RATE        = 50.0      # % per second at charging station
CHARGE_RADIUS      = 0.25      # metres — must be within this to count as charging

TASK_DONE_RADIUS   = 0.18      # metres — robot "completes" task when within this
STUCK_TIMEOUT      = 6.0       # seconds without movement → stuck
MOVE_THRESH        = 0.015     # metres — minimum motion to not be stuck

ALLOC_COOLDOWN     = 2.5       # seconds between allocation runs

CHARGING_POS       = (0.0, -2.2)

# ─────────────────────────────────────────────
# Scenario definition
# ─────────────────────────────────────────────
ROBOT_NAMES = ['epuck_1', 'epuck_2', 'epuck_3', 'epuck_4', 'epuck_5']
ROBOT_DEFS  = ['ROBOT_1',  'ROBOT_2',  'ROBOT_3',  'ROBOT_4',  'ROBOT_5']

INITIAL_TASKS = [
    {'id': 'task_h1', 'pos': ( 2.0,  2.0), 'priority': 3, 'deadline': 90.0},
    {'id': 'task_h2', 'pos': (-2.0,  1.8), 'priority': 3, 'deadline': 90.0},
    {'id': 'task_m1', 'pos': ( 1.8, -1.0), 'priority': 2, 'deadline': 120.0},
    {'id': 'task_m2', 'pos': (-1.0,  0.8), 'priority': 2, 'deadline': 120.0},
    {'id': 'task_l1', 'pos': (-2.0, -1.5), 'priority': 1, 'deadline': 160.0},
    {'id': 'task_l2', 'pos': ( 0.5,  1.8), 'priority': 1, 'deadline': 160.0},
]

# Tasks that appear dynamically during the simulation
DYNAMIC_TASKS = [
    {'id': 'dyn_h1', 'pos': ( 0.0,  2.0), 'priority': 3, 'deadline': 140.0, 'appear_at': 30.0},
    {'id': 'dyn_m1', 'pos': (-1.5,  0.3), 'priority': 2, 'deadline': 160.0, 'appear_at': 50.0},
    {'id': 'dyn_l1', 'pos': ( 1.0, -2.0), 'priority': 1, 'deadline': 180.0, 'appear_at': 80.0},
]

RESULTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results'
)


# ─────────────────────────────────────────────
# Helper: battery-aware A* factor
# ─────────────────────────────────────────────
def _bf(battery_pct: float) -> float:
    ratio = battery_pct / 100.0
    if ratio > 0.5:
        return 1.0
    if ratio > 0.3:
        return 1.5
    return 2.5


# ─────────────────────────────────────────────
# Supervisor controller
# ─────────────────────────────────────────────
class SupervisorController:

    def __init__(self):
        self.supervisor = Supervisor()
        self.dt = int(self.supervisor.getBasicTimeStep())  # ms

        # Build occupancy grid once
        self.grid = build_occupancy_grid()

        # Get references to robot nodes in the scene tree
        self.robot_nodes = {}
        for name, def_name in zip(ROBOT_NAMES, ROBOT_DEFS):
            node = self.supervisor.getFromDef(def_name)
            if node is None:
                print(f'[Supervisor] WARNING: could not find DEF {def_name}')
            self.robot_nodes[name] = node

        # Per-robot state
        self.state = {
            name: {
                'pos':            (0.0, 0.0),
                'prev_pos':       (0.0, 0.0),
                'battery':        BATTERY_MAX,
                'status':         'idle',      # idle|moving|returning|charging|stuck|dead
                'available':      True,
                'assigned_task':  None,
                'waypoints':      [],
                'wp_idx':         0,
                'last_move_t':    0.0,
                'cmd_fingerprint': '',          # detect when cmd changes
            }
            for name in ROBOT_NAMES
        }

        # Task pool
        self.tasks = {t['id']: dict(t, status='unassigned') for t in INITIAL_TASKS}
        self.pending_dynamic = list(DYNAMIC_TASKS)

        # Metrics
        self.metrics = MetricsCollector()

        self.sim_time        = 0.0
        self.last_alloc_time = -999.0
        self.last_status_t   = 0.0
        self.status_interval = 15.0

        print(f'[Supervisor] Started. Algorithm = {ALGORITHM.upper()}')
        print(f'[Supervisor] Grid built: {self.grid.shape}, '
              f'obstacle cells: {self.grid.sum()}')

        # Initialise positions
        self._update_positions()
        for name in ROBOT_NAMES:
            self.state[name]['prev_pos']    = self.state[name]['pos']
            self.state[name]['last_move_t'] = 0.0

    # ------------------------------------------------------------------
    # Supervisor-API helpers
    # ------------------------------------------------------------------

    def _get_pos(self, name: str):
        node = self.robot_nodes.get(name)
        if node is None:
            return (0.0, 0.0)
        p = node.getPosition()   # [x, y, z]
        return (p[0], p[2])      # ground-plane (x, z)

    def _write_cmd(self, name: str, cmd: dict):
        """Write a JSON command to the robot's customData field."""
        node = self.robot_nodes.get(name)
        if node is None:
            return
        s = json.dumps(cmd)
        if s != self.state[name]['cmd_fingerprint']:
            node.getField('customData').setSFString(s)
            self.state[name]['cmd_fingerprint'] = s

    def _send_waypoint(self, name: str):
        """Send the robot's current target waypoint via customData."""
        st = self.state[name]
        if st['status'] in ('charging', 'idle', 'dead'):
            self._write_cmd(name, {'type': 'idle'})
            return
        if st['status'] == 'returning':
            self._write_cmd(name, {'type': 'move', 'target': list(CHARGING_POS)})
            return
        if st['wp_idx'] < len(st['waypoints']):
            wp = st['waypoints'][st['wp_idx']]
            self._write_cmd(name, {'type': 'move', 'target': list(wp)})
        else:
            self._write_cmd(name, {'type': 'idle'})

    # ------------------------------------------------------------------
    # Per-step updates
    # ------------------------------------------------------------------

    def _update_positions(self):
        for name in ROBOT_NAMES:
            self.state[name]['pos'] = self._get_pos(name)

    def _drain_battery(self):
        for name, st in self.state.items():
            if st['status'] in ('idle', 'charging', 'dead'):
                continue
            dist = math.dist(st['pos'], st['prev_pos'])
            st['battery'] = max(0.0, st['battery'] - dist * BATTERY_DRAIN_PER_M)
            st['prev_pos'] = st['pos']

    def _charge_robots(self):
        for name, st in self.state.items():
            if st['status'] != 'charging':
                continue
            st['battery'] = min(BATTERY_MAX,
                                st['battery'] + CHARGE_RATE * self.dt / 1000.0)
            self.metrics.record_battery(name, st['battery'], self.sim_time)
            if st['battery'] >= 99.0:
                st['battery']   = BATTERY_MAX
                st['status']    = 'idle'
                st['available'] = True
                print(f'[Supervisor t={self.sim_time:.1f}] {name} fully charged → idle')

    def _check_battery_critical(self):
        for name, st in self.state.items():
            if st['status'] in ('returning', 'charging', 'dead'):
                continue
            self.metrics.record_battery(name, st['battery'], self.sim_time)
            if st['battery'] <= 0.0:
                if st['status'] != 'dead':
                    st['status']    = 'dead'
                    st['available'] = False
                    self.metrics.record_battery_failure(name, self.sim_time)
                    print(f'[Supervisor t={self.sim_time:.1f}] {name} BATTERY DEAD')
                    self._return_task(name, 'battery_dead')
            elif st['battery'] <= BATTERY_CRITICAL:
                print(f'[Supervisor t={self.sim_time:.1f}] {name} battery critical '
                      f'({st["battery"]:.1f}%) → return to charge')
                self._return_task(name, 'battery_critical')
                st['status']    = 'returning'
                st['available'] = False
                self._write_cmd(name, {'type': 'move', 'target': list(CHARGING_POS)})

    def _check_charging_arrival(self):
        for name, st in self.state.items():
            if st['status'] != 'returning':
                continue
            if math.dist(st['pos'], CHARGING_POS) <= CHARGE_RADIUS:
                st['status'] = 'charging'
                print(f'[Supervisor t={self.sim_time:.1f}] {name} arrived at charger')

    def _check_stuck(self):
        for name, st in self.state.items():
            if st['status'] != 'moving':
                continue
            moved = math.dist(st['pos'], st['prev_pos'])
            if moved >= MOVE_THRESH:
                st['last_move_t'] = self.sim_time
            elif self.sim_time - st['last_move_t'] > STUCK_TIMEOUT:
                print(f'[Supervisor t={self.sim_time:.1f}] {name} STUCK → realloc')
                self._return_task(name, 'robot_stuck')
                st['status']    = 'idle'
                st['available'] = True
                # Brief reverse command to help unstick
                self._write_cmd(name, {'type': 'back'})

    def _check_task_completion(self):
        for name, st in self.state.items():
            tid = st.get('assigned_task')
            if not tid or st['status'] != 'moving':
                continue
            task = self.tasks.get(tid)
            if not task or task['status'] == 'completed':
                continue
            if math.dist(st['pos'], task['pos']) <= TASK_DONE_RADIUS:
                task['status']  = 'completed'
                st['assigned_task'] = None
                st['status']    = 'idle'
                st['available'] = True
                st['waypoints'] = []
                st['wp_idx']    = 0
                self.metrics.record_completion(tid, self.sim_time, st['battery'])
                self.metrics.record_reallocation_resolved(tid, self.sim_time)
                self._write_cmd(name, {'type': 'idle'})
                print(f'[Supervisor t={self.sim_time:.1f}] {name} COMPLETED {tid}')

    def _advance_waypoints(self):
        """Check if robot reached current waypoint; send next if so."""
        for name, st in self.state.items():
            if st['status'] != 'moving' or st['wp_idx'] >= len(st['waypoints']):
                continue
            wp = st['waypoints'][st['wp_idx']]
            if math.dist(st['pos'], wp) <= 0.12:
                st['wp_idx'] += 1
                self._send_waypoint(name)

    def _check_dynamic_tasks(self):
        appeared = [t for t in self.pending_dynamic if t['appear_at'] <= self.sim_time]
        for t in appeared:
            task_def = dict(t, status='unassigned')
            self.tasks[t['id']] = task_def
            self.pending_dynamic.remove(t)
            print(f'[Supervisor t={self.sim_time:.1f}] Dynamic task {t["id"]} appeared '
                  f'(priority={t["priority"]})')
            if t['priority'] == 3:
                # High-priority arrival forces immediate re-allocation
                self.last_alloc_time = -999.0

    # ------------------------------------------------------------------
    # Reallocation helpers
    # ------------------------------------------------------------------

    def _return_task(self, robot_name: str, reason: str):
        st = self.state[robot_name]
        tid = st.get('assigned_task')
        if tid and self.tasks.get(tid, {}).get('status') != 'completed':
            self.tasks[tid]['status'] = 'unassigned'
            self.metrics.record_reallocation(tid, reason, self.sim_time)
            print(f'[Supervisor] Task {tid} returned to pool ({reason})')
        st['assigned_task'] = None
        st['waypoints']     = []
        st['wp_idx']        = 0

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def _run_allocation(self):
        if self.sim_time - self.last_alloc_time < ALLOC_COOLDOWN:
            return

        pending  = [t for t in self.tasks.values() if t['status'] == 'unassigned']
        idle_robots = {n: s for n, s in self.state.items()
                       if s['available'] and s['status'] == 'idle'}

        if not pending or not idle_robots:
            return

        robots_input = {
            n: {'pos': s['pos'], 'battery': s['battery'], 'available': True}
            for n, s in idle_robots.items()
        }

        print(f'[Supervisor t={self.sim_time:.1f}] Allocating — '
              f'{len(pending)} tasks, {len(idle_robots)} robots, algo={ALGORITHM}')

        if ALGORITHM == 'cbba':
            assignment = cbba_assign(robots_input, pending, self.grid)
        else:
            assignment = greedy_assign(robots_input, pending, self.grid)

        for task_id, robot_name in assignment.items():
            task = self.tasks[task_id]
            task['status'] = 'assigned'

            st = self.state[robot_name]
            st['assigned_task'] = task_id
            st['available']     = False
            st['status']        = 'moving'
            st['last_move_t']   = self.sim_time

            path = astar(st['pos'], task['pos'], self.grid, battery_factor=_bf(st['battery']))
            st['waypoints'] = path if path else [task['pos']]
            st['wp_idx']    = 0

            self.metrics.record_assignment(task_id, robot_name, self.sim_time, task['deadline'])
            self._send_waypoint(robot_name)

            print(f'  → {task_id} (prio={task["priority"]}) → {robot_name} '
                  f'({len(st["waypoints"])} waypoints, battery={st["battery"]:.1f}%)')

        self.last_alloc_time = self.sim_time

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _print_status(self):
        done  = sum(1 for t in self.tasks.values() if t['status'] == 'completed')
        total = len(self.tasks)
        print(f'\n[Supervisor t={self.sim_time:.0f}s] Tasks {done}/{total} | '
              f'Reallocs: {len(self.metrics.reallocation_events)}')
        for name, st in self.state.items():
            print(f'  {name}: {st["status"]:10s} bat={st["battery"]:5.1f}% '
                  f'task={st["assigned_task"]}')

    def _save_results(self):
        all_ids = list(self.tasks.keys())
        summary = self.metrics.get_summary(all_ids)

        print('\n' + '=' * 55)
        print(f'SIMULATION DONE — {ALGORITHM.upper()}')
        print('=' * 55)
        for k, v in summary.items():
            val_str = f'{v:.3f}' if isinstance(v, float) else str(v)
            print(f'  {k:<35} {val_str}')

        os.makedirs(RESULTS_DIR, exist_ok=True)
        outpath = os.path.join(RESULTS_DIR, f'metrics_{ALGORITHM}.json')
        self.metrics.save(outpath)
        print(f'\nSaved metrics → {outpath}')

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        while self.supervisor.step(self.dt) != -1:
            self.sim_time = self.supervisor.getTime()

            self._update_positions()
            self._check_dynamic_tasks()
            self._drain_battery()
            self._charge_robots()
            self._check_battery_critical()
            self._check_charging_arrival()
            self._check_stuck()
            self._check_task_completion()
            self._advance_waypoints()
            self._run_allocation()

            if self.sim_time - self.last_status_t >= self.status_interval:
                self._print_status()
                self.last_status_t = self.sim_time

            if self.sim_time >= SIM_DURATION:
                self._save_results()
                break

        self._save_results()


if __name__ == '__main__':
    ctrl = SupervisorController()
    ctrl.run()
