import json
import os
from datetime import datetime
from typing import Any


def _to_json_safe(val: Any) -> Any:
    """Convert numpy/scalar types cleanly and round floats to 4 decimals."""
    if isinstance(val, bool):
        return val
    if hasattr(val, "item"):  # numpy scalars / 0-d tensors
        val = val.item()
    if isinstance(val, float):
        return round(val, 4)
    if isinstance(val, (int, str)) or val is None:
        return val
    if isinstance(val, dict):
        return {k: _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(v) for v in val]
    return val


class JSONCollector:
    def __init__(self, model_name: str = "qmix_poc"):
        now = datetime.now()
        time_str = now.strftime("%Y%m%d-%H%M%S")
        self.save_path = f"{model_name}-{time_str}.json"
        self.logs = []

        os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
        with open(self.save_path, "w", encoding="utf-8") as f:
            f.write("[\n")
        self.first_entry = True

    def collect(
        self,
        episode: int,
        total_episodes: int,
        status: str = "NOMINAL",
        **kwargs: Any,
    ):
        """Log episode + all agnostic/QMIX telemetry kwargs directly to JSON."""
        entry = {
            "episode": int(episode) + 1,
            "total_episodes": int(total_episodes),
            "status": str(status).strip(),
        }
        for k, v in kwargs.items():
            entry[k] = _to_json_safe(v)

        self.logs.append(entry)

        with open(self.save_path, "a", encoding="utf-8") as f:
            if not self.first_entry:
                f.write(",\n")
            json.dump(entry, f, ensure_ascii=False)
            self.first_entry = False

    def close(self):
        """Close the JSON array cleanly at the end of the run."""
        with open(self.save_path, "a", encoding="utf-8") as f:
            f.write("\n]")