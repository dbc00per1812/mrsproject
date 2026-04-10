"""
Week 5-6: Metrics collection.

Tracks all evaluation metrics defined in the proposal:
  - Task completion rate
  - Reallocation event count
  - Average task completion time
  - Time lost to reallocation
  - Battery consumption per task
  - Robot battery failures
"""

import json
import os


class MetricsCollector:
    def __init__(self):
        # task_id -> (assign_time, robot_name)
        self.task_assignments: dict = {}
        # task_id -> complete_time
        self.task_completions: dict = {}
        # task_id -> deadline
        self.task_deadlines: dict = {}
        # [(sim_time, task_id, reason), ...]
        self.reallocation_events: list = []
        # robot_name -> [(sim_time, battery_pct), ...]
        self.battery_history: dict = {}
        # robot_name -> battery_pct at task completion
        self.battery_at_completion: dict = {}
        # [(sim_time, robot_name), ...]
        self.battery_failures: list = []
        # accumulated seconds lost to reallocation overhead
        self.time_lost_reallocation: float = 0.0

        self._realloc_start: dict = {}   # task_id -> time reallocation triggered

    # ------------------------------------------------------------------
    # Recording helpers
    # ------------------------------------------------------------------

    def record_assignment(self, task_id: str, robot: str, sim_time: float, deadline: float):
        self.task_assignments[task_id] = (sim_time, robot)
        self.task_deadlines[task_id] = deadline
        self._realloc_start.pop(task_id, None)   # clear any prior realloc timer

    def record_completion(self, task_id: str, sim_time: float, battery_left: float):
        self.task_completions[task_id] = sim_time
        self.battery_at_completion[task_id] = battery_left

    def record_reallocation(self, task_id: str, reason: str, sim_time: float):
        self.reallocation_events.append((sim_time, task_id, reason))
        self._realloc_start[task_id] = sim_time

    def record_reallocation_resolved(self, task_id: str, sim_time: float):
        if task_id in self._realloc_start:
            self.time_lost_reallocation += sim_time - self._realloc_start.pop(task_id)

    def record_battery(self, robot: str, battery: float, sim_time: float):
        self.battery_history.setdefault(robot, []).append((sim_time, battery))

    def record_battery_failure(self, robot: str, sim_time: float):
        self.battery_failures.append((sim_time, robot))

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def get_summary(self, all_task_ids: list) -> dict:
        total = len(all_task_ids)
        completed = len(self.task_completions)

        on_time = sum(
            1 for tid, t in self.task_completions.items()
            if t <= self.task_deadlines.get(tid, float('inf'))
        )

        completion_times = []
        for tid, complete_t in self.task_completions.items():
            assign_t, _ = self.task_assignments.get(tid, (0.0, None))
            completion_times.append(complete_t - assign_t)
        avg_completion = (sum(completion_times) / len(completion_times)
                          if completion_times else 0.0)

        # Battery consumed per completed task
        battery_consumed = []
        for tid in self.task_completions:
            start_battery = 100.0      # assumption: assigned from full charge cycle
            end_battery   = self.battery_at_completion.get(tid, start_battery)
            battery_consumed.append(max(0.0, start_battery - end_battery))
        avg_battery_per_task = (sum(battery_consumed) / len(battery_consumed)
                                if battery_consumed else 0.0)

        return {
            'total_tasks':             total,
            'completed_tasks':         completed,
            'completion_rate':         completed / max(1, total),
            'on_time_rate':            on_time / max(1, total),
            'reallocation_events':     len(self.reallocation_events),
            'avg_completion_time_s':   avg_completion,
            'time_lost_reallocation_s': self.time_lost_reallocation,
            'avg_battery_per_task_pct': avg_battery_per_task,
            'battery_failures':        len(self.battery_failures),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            'task_assignments':       {k: list(v) for k, v in self.task_assignments.items()},
            'task_completions':       self.task_completions,
            'task_deadlines':         self.task_deadlines,
            'reallocation_events':    self.reallocation_events,
            'battery_history':        self.battery_history,
            'battery_at_completion':  self.battery_at_completion,
            'battery_failures':       self.battery_failures,
            'time_lost_reallocation': self.time_lost_reallocation,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> 'MetricsCollector':
        with open(filepath) as f:
            data = json.load(f)
        mc = cls()
        mc.task_assignments       = {k: tuple(v) for k, v in data['task_assignments'].items()}
        mc.task_completions       = data['task_completions']
        mc.task_deadlines         = data['task_deadlines']
        mc.reallocation_events    = data['reallocation_events']
        mc.battery_history        = data['battery_history']
        mc.battery_at_completion  = data['battery_at_completion']
        mc.battery_failures       = data['battery_failures']
        mc.time_lost_reallocation = data['time_lost_reallocation']
        return mc
