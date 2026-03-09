from __future__ import annotations

import random
import time
from dataclasses import dataclass

from autoeval.agent.git_ops import GitOps
from autoeval.agent.propose import propose_suite_update
from autoeval.agent.reporting import update_leaderboard, write_report_card
from autoeval.config import (
    DEFAULT_AGENT_BRANCH,
    DEFAULT_K,
    DEFAULT_SEED,
    HOLDOUT_EVAL_PATH,
    MIN_DELTA,
    ROOT_DIR,
    SEED_EVAL_PATH,
)
from autoeval.evals.suite import EvalSuite, load_holdout_items
from autoeval.run_eval import evaluate_suite
from autoeval.systems import build_systems
from autoeval.targets.corpus import extract_entity_records, load_corpus
from autoeval.utils import read_jsonl, set_global_seed, stable_hash_file, write_jsonl


@dataclass
class AgentResult:
    iterations: int
    accepted: int
    best_fitness: float


def run_agent(
    minutes: float,
    seed: int = DEFAULT_SEED,
    min_delta: float = MIN_DELTA,
    max_iterations: int | None = None,
    enable_git: bool = True,
    branch_name: str = DEFAULT_AGENT_BRANCH,
    k: int = DEFAULT_K,
) -> AgentResult:
    set_global_seed(seed)
    rng = random.Random(seed)

    corpus = load_corpus()
    corpus_records = extract_entity_records(corpus)
    holdout_items = load_holdout_items()
    holdout_hash = stable_hash_file(HOLDOUT_EVAL_PATH)
    editable_items = read_jsonl(SEED_EVAL_PATH)
    corpus_doc_ids = set(corpus.doc_ids)
    systems = build_systems(corpus, seed=seed)

    git = GitOps(ROOT_DIR, enabled=enable_git)
    if git.available:
        git.checkout_branch(branch_name)

    baseline = evaluate_suite(EvalSuite(editable=editable_items, holdout=holdout_items), seed=seed, k=k, systems=systems, corpus=corpus)
    best_fitness = baseline["fitness"]["fitness"]

    deadline = time.monotonic() + (minutes * 60.0)
    iteration = 0
    accepted = 0

    while time.monotonic() < deadline:
        if max_iterations is not None and iteration >= max_iterations:
            break

        iteration += 1
        proposal = propose_suite_update(
            editable_items=editable_items,
            corpus_doc_ids=corpus_doc_ids,
            corpus_records=corpus_records,
            systems=systems,
            rng=rng,
        )

        if not proposal.added_items and not proposal.removed_items:
            print(f"iter={iteration} skipped (no valid proposals)")
            continue

        candidate_items = proposal.updated_items
        write_jsonl(SEED_EVAL_PATH, candidate_items)

        candidate = evaluate_suite(
            EvalSuite(editable=candidate_items, holdout=holdout_items),
            seed=seed,
            k=k,
            systems=systems,
            corpus=corpus,
        )
        candidate_fitness = candidate["fitness"]["fitness"]
        delta = candidate_fitness - best_fitness

        if delta >= min_delta:
            accepted += 1
            editable_items = candidate_items
            best_fitness = candidate_fitness

            base_sha = git.short_sha()
            report_payload = {
                "iteration": iteration,
                "accepted": True,
                "fitness": candidate["fitness"],
                "delta": delta,
                "added": len(proposal.added_items),
                "removed": len(proposal.removed_items),
                "rejected_candidates": proposal.rejected_count,
                "metrics": candidate["metrics"],
            }
            report_path = write_report_card(report_payload, base_sha)
            update_leaderboard(
                commit_sha=base_sha,
                fitness=candidate_fitness,
                dp_holdout=candidate["fitness"]["dp_holdout"],
                added=len(proposal.added_items),
                removed=len(proposal.removed_items),
            )

            commit_msg = (
                f"AutoEval: +{len(proposal.added_items)} -{len(proposal.removed_items)} "
                f"fitness={candidate_fitness:.4f}"
            )
            committed = git.commit(
                paths=[str(SEED_EVAL_PATH), str(report_path), "leaderboard.md"],
                message=commit_msg,
            )
            commit_sha = committed if committed is not None else base_sha

            print(
                f"iter={iteration} accepted delta={delta:.4f} "
                f"fitness={candidate_fitness:.4f} +{len(proposal.added_items)} -{len(proposal.removed_items)} "
                f"sha={commit_sha}"
            )
        else:
            write_jsonl(SEED_EVAL_PATH, editable_items)
            print(f"iter={iteration} rejected delta={delta:.4f}")

        if stable_hash_file(HOLDOUT_EVAL_PATH) != holdout_hash:
            raise RuntimeError("Holdout file changed during agent run; this is disallowed.")

    return AgentResult(iterations=iteration, accepted=accepted, best_fitness=best_fitness)
