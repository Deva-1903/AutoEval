from autoeval.agent.loop import run_agent
from autoeval.config import HOLDOUT_EVAL_PATH, LEADERBOARD_PATH, REPORTS_DIR, SEED_EVAL_PATH
from autoeval.utils import stable_hash_file


def test_agent_does_not_modify_holdout_file():
    holdout_before = stable_hash_file(HOLDOUT_EVAL_PATH)
    seed_before = SEED_EVAL_PATH.read_text(encoding="utf-8")
    leaderboard_before = LEADERBOARD_PATH.read_text(encoding="utf-8")
    existing_reports = set(REPORTS_DIR.glob("*.json"))
    try:
        run_agent(minutes=0.05, max_iterations=1, enable_git=False)
    finally:
        SEED_EVAL_PATH.write_text(seed_before, encoding="utf-8")
        LEADERBOARD_PATH.write_text(leaderboard_before, encoding="utf-8")
        for path in set(REPORTS_DIR.glob("*.json")) - existing_reports:
            path.unlink()

    holdout_after = stable_hash_file(HOLDOUT_EVAL_PATH)
    assert holdout_before == holdout_after
