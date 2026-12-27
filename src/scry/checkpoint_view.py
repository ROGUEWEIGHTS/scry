# Depends on: json, pathlib.
# Provides: Standard-library renderer for a self-contained scry checkpoint heatmap.
import json
from pathlib import Path


def render(report):
    payload = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    return Path(__file__).with_name("checkpoint_view.html").read_text().replace("/*DATA*/", payload)
