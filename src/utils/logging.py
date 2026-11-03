import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List


class ExperimentLogger:
    """Structured logger writing console progress, step CSVs, eval JSONLs, and final summary JSON."""

    def __init__(self, run_id: str, out_root: str = "outputs") -> None:
        self.run_id = run_id
        self.out_root = Path(out_root)
        self.log_dir = self.out_root / "logs" / run_id
        self.metrics_dir = self.out_root / "metrics"
        self.summaries_dir = self.out_root / "summaries"

        for d in (self.log_dir, self.metrics_dir, self.summaries_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.train_csv_path = self.log_dir / "train_steps.csv"
        self.val_csv_path = self.log_dir / "val_intervals.csv"
        self.char_milestone_csv_path = self.log_dir / "matched_char_evals.csv"
        self.events_jsonl_path = self.log_dir / "events.jsonl"
        self.summary_json_path = self.summaries_dir / f"{run_id}.json"

    def info(self, msg: str) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] [{self.run_id}] {msg}"
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="backslashreplace").decode("ascii"), flush=True)
        with open(self.events_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": timestamp, "event": "info", "message": msg}) + "\n")

    def log_train_step(self, row: Dict[str, Any]) -> None:
        write_header = not self.train_csv_path.exists()
        with open(self.train_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def log_val_interval(self, row: Dict[str, Any]) -> None:
        write_header = not self.val_csv_path.exists()
        with open(self.val_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        with open(self.events_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "validation", **row}) + "\n")

    def log_char_milestone(self, row: Dict[str, Any]) -> None:
        write_header = not self.char_milestone_csv_path.exists()
        with open(self.char_milestone_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def save_summary(self, summary: Dict[str, Any]) -> Path:
        with open(self.summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return self.summary_json_path

