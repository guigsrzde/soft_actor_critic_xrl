"""Minimal stand-in for rllab.misc.logger: record_tabular / dump_tabular -> progress.csv.

Column names match the original code, so the original plotting habits
(`return-average` vs `epoch`) carry over.
"""
import csv
import json
import os


class Logger:
    def __init__(self, log_dir=None):
        self.log_dir = log_dir
        self._row, self._keys, self._csv = {}, None, None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def record_tabular(self, key, value):
        self._row[key] = float(value)

    def log_variant(self, variant):
        if self.log_dir:
            with open(os.path.join(self.log_dir, "variant.json"), "w") as f:
                json.dump(variant, f, indent=2, default=str)

    def dump_tabular(self, keys_to_print=("epoch", "total-samples", "return-average",
                                          "mean-sq-bellman-error1", "time-total")):
        print(" | ".join(f"{k} {self._row[k]:.4g}" for k in keys_to_print if k in self._row), flush=True)
        if self.log_dir:
            path = os.path.join(self.log_dir, "progress.csv")
            if self._keys is None:
                self._keys = list(self._row)
                self._csv = open(path, "w", newline="")
                self._writer = csv.DictWriter(self._csv, fieldnames=self._keys, extrasaction="ignore")
                self._writer.writeheader()
            self._writer.writerow(self._row)
            self._csv.flush()
        self._row = {}

    def close(self):
        if self._csv:
            self._csv.close()
