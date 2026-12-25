import csv
import math
import random
from pathlib import Path


def generate_csv(path: Path, rows: int = 180, seed: int = 42) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ts", "cpu", "queue_depth", "gc_pause_ms", "p99_ms", "net_retrans", "io_wait"])
        for t in range(rows):
            base = math.sin(t / 14.0)
            cpu = 42.0 + 9.0 * base + rng.gauss(0, 1.4)
            queue = 10.0 + 3.5 * base + rng.gauss(0, 0.7)
            gc = 16.0 + rng.gauss(0, 1.8)
            p99 = 78.0 + 14.0 * base + rng.gauss(0, 2.8)
            retrans = 1.2 + rng.gauss(0, 0.25)
            iowait = 4.0 + 1.2 * math.cos(t / 10.0) + rng.gauss(0, 0.4)

            # Изолированный всплеск GC
            if t == 40:
                gc += 32.0
            # Каскадный сбой с перестройкой корреляций
            if 95 <= t <= 118:
                cpu += 36.0
                queue += 28.0
                p99 += 155.0
                retrans += 5.5
                iowait += 18.0
            writer.writerow([
                t,
                round(cpu, 3),
                round(queue, 3),
                round(gc, 3),
                round(p99, 3),
                round(max(retrans, 0.0), 3),
                round(max(iowait, 0.0), 3),
            ])
