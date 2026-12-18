"""Read live E3A timing logs without loading torch or touching the training process."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    rows = {}
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            rows[row["epoch"], row["batch"]] = row
    return rows


def report(folder, last, source, ranks):
    logs = [read(folder / f"timing_rank{rank}.jsonl") for rank in range(ranks)]
    keys = sorted(set.intersection(*(set(r) for r in logs)))[-last:]
    if not keys:
        raise SystemExit("No completed intervals shared by all ranks yet")
    print(f"Shared intervals: {len(keys)}, (epoch,batch) {keys[0]} to {keys[-1]}. Times in ms.")
    print(
        " Rank Source       N    Data    Fwd  Loss+DDP    Local   Stats   Check   Back  Update   Sum"
    )
    for rank, log in enumerate(logs):
        for name in sorted({s for k in keys for s in log[k]["mean_ms"]}):
            rows = [log[k]["mean_ms"][name] for k in keys if name in log[k]["mean_ms"]]
            n = sum(r["batches"] for r in rows)

            def avg(field, rows=rows, n=n):
                if not all(field in r for r in rows):
                    return None
                return sum(r[field] * r["batches"] for r in rows) / n

            fields = (
                "data",
                "forward",
                "loss",
                "local_loss",
                "stats_sync",
                "check_sync",
                "backward",
                "update",
            )
            values = [avg(f) for f in fields]
            total = sum(avg(f) for f in ("data", "forward", "loss", "backward", "update"))
            print(
                f"{rank:5} {name:<8} {n:5} "
                + " ".join(f"{v:7.1f}" if v is not None else "      -" for v in values)
                + f" {total:7.1f}"
            )
    print("Local + Stats + Check are within Loss+DDP. Sync includes peer waits. '-' = unavailable.")
    steps = []
    for k in keys:
        parts = [log[k].get("steps_ms", []) for log in logs]
        if not parts[0] or len({len(p) for p in parts}) != 1:
            continue
        for i, group in enumerate(zip(*parts, strict=True)):
            if all(r["source"] == source for r in group):
                steps.append((k[0], k[1] - len(parts[0]) + 1 + i, group))
    if not steps:
        print(f"Recent {source} interval means (Data/Fwd/Loss+DDP by rank):")
        for k in keys[-6:]:
            print(
                k,
                *(
                    "/".join(str(row[f]) for f in ("data", "forward", "loss"))
                    if (row := log[k]["mean_ms"].get(source))
                    else "-"
                    for log in logs
                ),
            )
        return
    print(
        f"{source} paired steps: {len(steps)}. Slowest rank per step, mean / p95 / maximum (epoch,batch)"
    )
    for field in (
        "data",
        "forward",
        "local_loss",
        "stats_sync",
        "check_sync",
        "backward",
        "update",
    ):
        pairs = sorted(
            (max(r.get(field, 0) for r in rows), e, b)
            for e, b, rows in steps
            if any(field in r for r in rows)
        )
        if not pairs:
            continue
        peak, e, b = pairs[-1]
        print(
            f"{field:12} {mean(p[0] for p in pairs):7.1f} {pairs[math.ceil(0.95 * len(pairs)) - 1][0]:7.1f} {peak:7.1f} ({e},{b})"
        )
    if ranks > 1:

        def wait(item):
            return max(r.get("stats_sync", 0) for r in item[2])

        print("Largest stats waits. Each rank: Data/Fwd/Local/Stats/Check")
        for e, b, rows in sorted(steps, key=wait, reverse=True)[:3]:
            print(
                (e, b),
                *(
                    "/".join(
                        str(r.get(f, "-"))
                        for f in ("data", "forward", "local_loss", "stats_sync", "check_sync")
                    )
                    for r in rows
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("outputs/epic_three_bs4"))
    parser.add_argument("--last", type=int, default=10)
    parser.add_argument("--source", default="epic")
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()
    if min(args.last, args.ranks) < 1:
        parser.error("last and ranks must be positive")
    report(args.folder, args.last, args.source, args.ranks)
