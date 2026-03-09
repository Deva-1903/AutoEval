from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autoeval.config import LEADERBOARD_PATH, REPORTS_DIR
from autoeval.utils import ensure_dir, timestamp_utc


def write_report_card(report_payload: dict[str, Any], shortsha: str) -> Path:
    ensure_dir(REPORTS_DIR)
    ts = timestamp_utc()
    path = REPORTS_DIR / f"{ts}_{shortsha}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, sort_keys=True)
    return path


def _parse_existing_rows(path: Path) -> list[str]:
    if not path.exists():
        return []
    rows: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        if "Timestamp" in line or "---" in line:
            continue
        rows.append(line)
    return rows


def update_leaderboard(
    commit_sha: str,
    fitness: float,
    dp_holdout: float,
    added: int,
    removed: int,
) -> None:
    rows = _parse_existing_rows(LEADERBOARD_PATH)
    ts = timestamp_utc()
    new_row = f"| {ts} | {commit_sha} | {fitness:.4f} | {dp_holdout:.4f} | +{added} / -{removed} |"
    rows.append(new_row)
    rows = rows[-10:]

    content = [
        "# AutoEval Leaderboard",
        "",
        "Last 10 accepted agent commits.",
        "",
        "| Timestamp (UTC) | Commit | Fitness | DP_holdout | Change |",
        "|---|---|---:|---:|---|",
        *rows,
        "",
    ]
    LEADERBOARD_PATH.write_text("\n".join(content), encoding="utf-8")
