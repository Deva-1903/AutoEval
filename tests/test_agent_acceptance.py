from autoeval.agent.loop import run_agent
from autoeval.config import LEADERBOARD_PATH, REPORTS_DIR, SEED_EVAL_PATH


def test_agent_accepts_first_improvement():
    seed_before = SEED_EVAL_PATH.read_text(encoding="utf-8")
    leaderboard_before = LEADERBOARD_PATH.read_text(encoding="utf-8")
    existing_reports = set(REPORTS_DIR.glob("*.json"))
    try:
        result = run_agent(minutes=0.05, max_iterations=1, enable_git=False)
    finally:
        SEED_EVAL_PATH.write_text(seed_before, encoding="utf-8")
        LEADERBOARD_PATH.write_text(leaderboard_before, encoding="utf-8")
        for path in set(REPORTS_DIR.glob("*.json")) - existing_reports:
            path.unlink()

    assert result.accepted == 1
