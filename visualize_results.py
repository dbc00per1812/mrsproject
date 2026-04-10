"""
Week 6: Visualise simulation results.

Loads results/metrics_greedy.json and results/metrics_cbba.json produced by
the supervisor controller and generates four comparison figures:

  1. Battery timelines for each robot (greedy vs cbba)
  2. Task Gantt chart (assign → complete, coloured by robot)
  3. Completion rate & on-time rate bar chart
  4. Reallocation event count bar chart

Run from the project root:
    python visualize_results.py
"""

import json
import math
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_metrics(algo: str) -> dict:
    path = os.path.join(RESULTS_DIR, f'metrics_{algo}.json')
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1: Battery timelines
# ---------------------------------------------------------------------------

def plot_battery_timelines(data_greedy: dict, data_cbba: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    fig.suptitle('Battery Level Over Time', fontsize=14, fontweight='bold')

    for ax, data, title in [
        (axes[0], data_greedy, 'Greedy'),
        (axes[1], data_cbba,   'CBBA'),
    ]:
        history = data.get('battery_history', {})
        if not history:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)
        else:
            cmap = plt.get_cmap('tab10')
            for idx, (robot, readings) in enumerate(sorted(history.items())):
                if not readings:
                    continue
                times    = [r[0] for r in readings]
                batteries = [r[1] for r in readings]
                ax.plot(times, batteries, label=robot,
                        color=cmap(idx % 10), linewidth=1.5)

            # Mark battery failures
            for t, robot in data.get('battery_failures', []):
                ax.axvline(x=t, color='red', linestyle='--', alpha=0.5,
                           linewidth=0.8)

        ax.set_title(title)
        ax.set_xlabel('Simulation time (s)')
        ax.set_ylabel('Battery (%)')
        ax.set_ylim(0, 105)
        ax.axhline(20, color='red', linestyle=':', linewidth=0.8,
                   label='Critical (20%)')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(fig, 'battery_timelines.png')


# ---------------------------------------------------------------------------
# Figure 2: Task Gantt chart
# ---------------------------------------------------------------------------

def _robot_color_map(data_greedy: dict, data_cbba: dict) -> dict:
    robots = set()
    for data in (data_greedy, data_cbba):
        for task_id, (_, robot) in data.get('task_assignments', {}).items():
            robots.add(robot)
    cmap = plt.get_cmap('tab10')
    return {r: cmap(i % 10) for i, r in enumerate(sorted(robots))}

def plot_gantt(data_greedy: dict, data_cbba: dict):
    color_map = _robot_color_map(data_greedy, data_cbba)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle('Task Assignment Gantt Chart', fontsize=14, fontweight='bold')

    for ax, data, title in [
        (axes[0], data_greedy, 'Greedy'),
        (axes[1], data_cbba,   'CBBA'),
    ]:
        assignments  = data.get('task_assignments', {})
        completions  = data.get('task_completions', {})
        deadlines    = data.get('task_deadlines', {})
        task_ids     = sorted(assignments.keys())

        for y_pos, tid in enumerate(task_ids):
            assign_t, robot = assignments[tid]
            complete_t = completions.get(tid)
            deadline   = deadlines.get(tid, None)

            end = complete_t if complete_t is not None else assign_t + 30
            duration = end - assign_t
            color = color_map.get(robot, 'grey')

            bar = ax.barh(y_pos, duration, left=assign_t,
                          color=color, edgecolor='black', linewidth=0.5,
                          alpha=0.85)

            # Hatching for missed deadline
            if deadline and complete_t and complete_t > deadline:
                ax.barh(y_pos, duration, left=assign_t,
                        color='none', edgecolor='red', linewidth=1.0,
                        hatch='//', alpha=1.0)

            # Deadline marker
            if deadline:
                ax.axvline(x=deadline, ymin=(y_pos) / max(len(task_ids), 1),
                           ymax=(y_pos + 1) / max(len(task_ids), 1),
                           color='orange', linewidth=0.8, alpha=0.7)

        ax.set_yticks(range(len(task_ids)))
        ax.set_yticklabels(task_ids, fontsize=7)
        ax.set_xlabel('Simulation time (s)')
        ax.set_title(title)
        ax.grid(True, axis='x', alpha=0.3)

        # Legend for robots
        patches = [mpatches.Patch(color=color_map[r], label=r)
                   for r in sorted(color_map)]
        ax.legend(handles=patches, fontsize=7, loc='upper right')

    plt.tight_layout()
    _save(fig, 'task_gantt.png')


# ---------------------------------------------------------------------------
# Figure 3: Completion & on-time rates
# ---------------------------------------------------------------------------

def plot_completion_rates(summary_greedy: dict, summary_cbba: dict):
    metrics = ['completion_rate', 'on_time_rate']
    labels  = ['Completion Rate', 'On-Time Rate']

    greedy_vals = [summary_greedy.get(m, 0.0) * 100 for m in metrics]
    cbba_vals   = [summary_cbba.get(m, 0.0)   * 100 for m in metrics]

    x   = np.arange(len(labels))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))

    bars_g = ax.bar(x - w/2, greedy_vals, w, label='Greedy', color='steelblue')
    bars_c = ax.bar(x + w/2, cbba_vals,   w, label='CBBA',   color='darkorange')

    ax.set_ylabel('Rate (%)')
    ax.set_title('Task Completion & On-Time Rates', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    for bars in (bars_g, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    _save(fig, 'completion_rates.png')


# ---------------------------------------------------------------------------
# Figure 4: Reallocation & battery failures
# ---------------------------------------------------------------------------

def plot_reallocation(summary_greedy: dict, summary_cbba: dict):
    metrics = ['reallocation_events', 'battery_failures']
    labels  = ['Reallocation Events', 'Battery Failures']

    greedy_vals = [summary_greedy.get(m, 0) for m in metrics]
    cbba_vals   = [summary_cbba.get(m, 0)   for m in metrics]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))

    bars_g = ax.bar(x - w/2, greedy_vals, w, label='Greedy', color='steelblue')
    bars_c = ax.bar(x + w/2, cbba_vals,   w, label='CBBA',   color='darkorange')

    ax.set_ylabel('Count')
    ax.set_title('Reallocation Events & Battery Failures', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    for bars in (bars_g, bars_c):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(str(int(h)),
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    _save(fig, 'reallocation_events.png')


# ---------------------------------------------------------------------------
# Figure 5: Summary stats table
# ---------------------------------------------------------------------------

def plot_summary_table(summary_greedy: dict, summary_cbba: dict):
    rows = [
        ('Total tasks',                  'total_tasks',              '{:.0f}'),
        ('Completed tasks',              'completed_tasks',           '{:.0f}'),
        ('Completion rate',              'completion_rate',           '{:.1%}'),
        ('On-time rate',                 'on_time_rate',              '{:.1%}'),
        ('Reallocation events',          'reallocation_events',       '{:.0f}'),
        ('Avg completion time (s)',      'avg_completion_time_s',     '{:.1f}'),
        ('Time lost to realloc (s)',     'time_lost_reallocation_s',  '{:.1f}'),
        ('Avg battery per task (%)',     'avg_battery_per_task_pct',  '{:.1f}'),
        ('Battery failures',             'battery_failures',          '{:.0f}'),
    ]

    col_labels = ['Metric', 'Greedy', 'CBBA']
    table_data = []
    for label, key, fmt in rows:
        g = summary_greedy.get(key, 'N/A')
        c = summary_cbba.get(key, 'N/A')
        gstr = fmt.format(g) if isinstance(g, (int, float)) else str(g)
        cstr = fmt.format(c) if isinstance(c, (int, float)) else str(c)
        table_data.append([label, gstr, cstr])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis('off')
    tbl = ax.table(cellText=table_data, colLabels=col_labels,
                   cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.6)

    # Header styling
    for j in range(3):
        tbl[0, j].set_facecolor('#2c3e50')
        tbl[0, j].set_text_props(color='white', fontweight='bold')

    # Alternating row shading
    for i in range(1, len(rows) + 1):
        color = '#ecf0f1' if i % 2 == 0 else 'white'
        for j in range(3):
            tbl[i, j].set_facecolor(color)

    ax.set_title('Simulation Summary — Greedy vs CBBA',
                 fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    _save(fig, 'summary_table.png')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save(fig, filename: str):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def _build_summary(data: dict, algo: str) -> dict:
    """Build a summary dict from raw metrics data (mirrors MetricsCollector.get_summary)."""
    if not data:
        print(f'[warn] No data for {algo}')
        return {}

    assignments = data.get('task_assignments', {})
    completions = data.get('task_completions', {})
    deadlines   = data.get('task_deadlines', {})
    all_ids     = list(assignments.keys())
    total       = len(all_ids)
    completed   = len(completions)

    on_time = sum(
        1 for tid, t in completions.items()
        if t <= deadlines.get(tid, math.inf)
    )

    completion_times = []
    for tid, complete_t in completions.items():
        assign_t, _ = assignments.get(tid, (0.0, None))
        completion_times.append(complete_t - assign_t)

    avg_completion = (sum(completion_times) / len(completion_times)
                      if completion_times else 0.0)

    battery_at = data.get('battery_at_completion', {})
    battery_consumed = [max(0.0, 100.0 - battery_at.get(tid, 100.0))
                        for tid in completions]
    avg_battery = (sum(battery_consumed) / len(battery_consumed)
                   if battery_consumed else 0.0)

    return {
        'total_tasks':              total,
        'completed_tasks':          completed,
        'completion_rate':          completed / max(1, total),
        'on_time_rate':             on_time / max(1, total),
        'reallocation_events':      len(data.get('reallocation_events', [])),
        'avg_completion_time_s':    avg_completion,
        'time_lost_reallocation_s': data.get('time_lost_reallocation', 0.0),
        'avg_battery_per_task_pct': avg_battery,
        'battery_failures':         len(data.get('battery_failures', [])),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    data_greedy = load_metrics('greedy')
    data_cbba   = load_metrics('cbba')

    if not data_greedy and not data_cbba:
        print('No result files found in results/. Run the simulation first.')
        print('  Greedy: ALLOCATION_ALGO=greedy webots worlds/disaster_relief.wbt')
        print('  CBBA:   ALLOCATION_ALGO=cbba   webots worlds/disaster_relief.wbt')
        sys.exit(1)

    summary_greedy = _build_summary(data_greedy, 'greedy')
    summary_cbba   = _build_summary(data_cbba,   'cbba')

    plot_battery_timelines(data_greedy, data_cbba)
    plot_gantt(data_greedy, data_cbba)
    plot_completion_rates(summary_greedy, summary_cbba)
    plot_reallocation(summary_greedy, summary_cbba)
    plot_summary_table(summary_greedy, summary_cbba)

    print('\n=== Summary ===')
    print(f"{'Metric':<35} {'Greedy':>12} {'CBBA':>12}")
    print('-' * 60)
    for key, label, fmt in [
        ('completion_rate',          'Completion rate',          '{:.1%}'),
        ('on_time_rate',             'On-time rate',             '{:.1%}'),
        ('reallocation_events',      'Reallocation events',      '{:.0f}'),
        ('avg_completion_time_s',    'Avg completion time (s)',  '{:.1f}'),
        ('time_lost_reallocation_s', 'Time lost to realloc (s)', '{:.1f}'),
        ('avg_battery_per_task_pct', 'Avg battery per task (%)', '{:.1f}'),
        ('battery_failures',         'Battery failures',          '{:.0f}'),
    ]:
        g = summary_greedy.get(key, 'N/A')
        c = summary_cbba.get(key, 'N/A')
        gstr = fmt.format(g) if isinstance(g, (int, float)) else str(g)
        cstr = fmt.format(c) if isinstance(c, (int, float)) else str(c)
        print(f'{label:<35} {gstr:>12} {cstr:>12}')


if __name__ == '__main__':
    main()
