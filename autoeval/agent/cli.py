from __future__ import annotations

import argparse

from autoeval.agent.loop import run_agent
from autoeval.config import DEFAULT_AGENT_BRANCH, DEFAULT_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoEval suite-evolution agent")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--branch", type=str, default=DEFAULT_AGENT_BRANCH)
    parser.add_argument("--no-git", action="store_true")
    args = parser.parse_args()

    kwargs = {}
    if args.min_delta is not None:
        kwargs["min_delta"] = args.min_delta

    result = run_agent(
        minutes=args.minutes,
        seed=args.seed,
        enable_git=not args.no_git,
        branch_name=args.branch,
        **kwargs,
    )
    print(
        f"agent finished: iterations={result.iterations} "
        f"accepted={result.accepted} best_fitness={result.best_fitness:.4f}"
    )


if __name__ == "__main__":
    main()
