import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_task(task_name: str):
    task_path = DATA_DIR / f"{task_name}.json"
    with open(task_path, "r", encoding="utf-8") as f:
        return json.load(f)