import csv
import json
import os


# Appends rows to CSV files inside a run directory. The header is fixed by
# the first row written to each file, so callers must keep their keys stable.
class RunLogger:
    def __init__(self, run_dir):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self._files = {}
        self._writers = {}

    def log(self, name, row):
        if name not in self._writers:
            f = open(os.path.join(self.run_dir, f"{name}.csv"), "w", newline="")
            writer = csv.DictWriter(f, fieldnames=list(row), restval="")
            writer.writeheader()
            self._files[name] = f
            self._writers[name] = writer
        self._writers[name].writerow(row)
        self._files[name].flush()

    def write_json(self, name, data):
        with open(os.path.join(self.run_dir, f"{name}.json"), "w") as f:
            json.dump(data, f, indent=2)

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()
        self._writers.clear()
