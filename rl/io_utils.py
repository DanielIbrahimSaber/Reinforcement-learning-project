"""Small IO helpers.

The project lives inside a OneDrive folder, and OneDrive periodically locks files
while syncing, which surfaces as `PermissionError` on Windows. Writes therefore
retry, then fall back to a timestamped filename instead of losing a run.
"""

import csv
import time
from pathlib import Path
from typing import Iterable


def write_csv(path: Path, header: list, rows: Iterable, attempts: int = 5) -> Path:
    last_exc = None
    for i in range(attempts):
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
            return path
        except (PermissionError, OSError) as exc:  # OneDrive / antivirus lock
            last_exc = exc
            time.sleep(1.0 + i)

    fallback = path.with_name(f"{path.stem}_{int(time.time())}{path.suffix}")
    with open(fallback, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"warning: {path} is locked ({last_exc}); wrote {fallback} instead")
    return fallback
