"""Token-matched comparison for the research question: better programs under a fixed token budget?

PYTHONPATH=templates/problem python3 -m helpsteer_problem.token_budget runs/hs-mem*-r* [--plot figure.png]
Stdlib only (matplotlib only for --plot). progress.json gives the population leader's last-known in-loop
score after every proposal; api_usage/ gives the provider-reported tokens of every call. They are joined
by time (proposals run one at a time). Conditions are compared at fractions of the largest budget that
every run reached, with scores shown as percent RMSE reduction vs length-only.
"""
import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

from helpsteer_problem.analyze import permutation_p, reduction

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
LABELS = {"mem0": "No memory", "mem05": "Memory (50% inclusion)"}


def condition(name):
    return re.fullmatch(r"hs-(.+)-r\d+", name).group(1)


def curve(run):
    """[(cumulative tokens, completed proposals, leader score)] after each committed proposal, and total tokens."""
    records = [json.loads(path.read_text()) for path in (run / "api_usage").glob("*.json")]
    calls = sorted((datetime.fromisoformat(record["finished_at"]),
                    sum((record.get("usage") or {}).get(key) or 0 for key in ("prompt_tokens", "completion_tokens")))
                   for record in records if record.get("finished_at"))
    points, index, used = [], 0, 0
    for row in sorted(json.loads((run / "progress.json").read_text())["rows"], key=lambda row: row["completed_proposals"]):
        moment = datetime.fromisoformat(row["recorded_at"])
        while index < len(calls) and calls[index][0] <= moment:
            used += calls[index][1]
            index += 1
        points.append((used, row["completed_proposals"], row["best_score"]))
    return points, sum(tokens for _, tokens in calls)


def at(points, budget):
    """The last committed point within the budget (the first point always costs 0 tokens)."""
    return [point for point in points if point[0] <= budget][-1]


def mean_over(points, budget):
    """Token-weighted mean RMSE reduction of the leader over [0, budget] (area under the step curve / budget)."""
    ends = [min(point[0], budget) for point in points[1:]] + [budget]
    return sum(reduction(score) * (end - min(start, budget))
               for (start, _, score), end in zip(points, ends)) / budget


def plot(curves, budget, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(muted)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    steps = [budget * i / 400 for i in range(401)]
    # Every comparison is within the common budget, so the axis ends there and the labels sit at the line ends.
    right = budget / 1e6
    ends = []
    for name, color, style in zip(sorted({condition(run) for run in curves}), ("#257de0", "#f47230"), ("-", "--")):
        runs = [points for run, points in curves.items() if condition(run) == name]
        for points in runs:
            ax.step([p[0] / 1e6 for p in points], [reduction(p[2]) for p in points], where="post",
                    color=color, alpha=0.3, linewidth=0.8)
        mean = [statistics.fmean(reduction(at(points, step)[2]) for points in runs) for step in steps]
        ax.plot([step / 1e6 for step in steps], mean, color=color, linewidth=2.2, linestyle=style,
                label=f"{LABELS.get(name, name)}, mean of {len(runs)}")
        ends.append((mean[-1], LABELS.get(name, name)))
    ax.plot([], [], color=muted, alpha=0.4, linewidth=0.8, label="individual runs")
    ax.set_xlim(0, right)
    # Direct labels in the right margin at each mean's end value, pushed apart when they would overlap.
    low, high = ax.get_ylim()
    previous = None
    for value, label in sorted(ends):
        value = value if previous is None else max(value, previous + 0.05 * (high - low))
        ax.annotate(label, (right, value), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=ink, annotation_clip=False)
        previous = value
    ax.set_xlabel("Cumulative LLM tokens (millions), up to the smallest run total", color=ink)
    ax.set_ylabel("RMSE reduction vs length-only (%)\nbest program, in-loop validation", color=ink)
    ax.tick_params(colors=muted)
    # Below the axes so it never covers a run; tight bbox keeps it and the margin labels in the image.
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    loaded = {run.name: curve(run) for run in args.runs}
    curves = {name: points for name, (points, _) in loaded.items()}
    budget = min(points[-1][0] for points in curves.values())
    rows = {}
    for name, (points, total) in loaded.items():
        rows[name] = {**{f"reduction_at_{int(fraction * 100)}pct_budget": reduction(at(points, fraction * budget)[2])
                         for fraction in FRACTIONS},
                      "mean_reduction_over_budget": mean_over(points, budget),
                      "proposals_within_budget": at(points, budget)[1],
                      "total_tokens": total, "tokens_per_proposal": total / points[-1][1]}
    conditions = sorted({condition(name) for name in rows})
    print(f"common budget: {budget:,} tokens (smallest run total; every run is compared within it)")
    print(f"{'metric':30}" + "".join(f"{name:>20}" for name in conditions) + "   perm_p")
    tests = {}
    for key in next(iter(rows.values())):
        groups = [[rows[name][key] for name in rows if condition(name) == group] for group in conditions]
        cells = "".join(f"{statistics.fmean(values):>11.4g} ± {statistics.stdev(values):<6.2g}" for values in groups)
        if len(groups) == 2 and len(set(groups[0] + groups[1])) > 1:
            tests[key] = permutation_p(*groups)
        print(f"{key:30}{cells}" + (f"   {tests[key]:.3g}" if key in tests else ""))
    output = args.runs[0].parent / "token_budget.json"
    output.write_text(json.dumps({"budget_tokens": budget, "runs": rows, "permutation_p": tests,
                                  "curves": curves}, indent=2))
    print(f"Saved {output}")
    if args.plot:
        plot(curves, budget, args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    points = [(0, 0, 0.5), (100, 1, 1 / 1.9), (300, 2, 1 / 1.8)]
    assert at(points, 250) == (100, 1, 1 / 1.9) and abs(mean_over(points, 200) - 5) < 1e-9
    main()
