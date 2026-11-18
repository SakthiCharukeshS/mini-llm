import csv
import os
import time


class CSVLogger:
    """Writes one row of metrics per call, so you can plot the loss curve later."""

    def __init__(self, run_name: str, root: str = "runs"):
        os.makedirs(root, exist_ok=True)
        self.path = os.path.join(root, f"{run_name}_{int(time.time())}.csv")
        self._f = open(self.path, "w", newline="")
        self._writer = None

    def log(self, **metrics):
        if self._writer is None:
            self._writer = csv.DictWriter(self._f, fieldnames=list(metrics))
            self._writer.writeheader()
        self._writer.writerow(metrics)
        self._f.flush()
