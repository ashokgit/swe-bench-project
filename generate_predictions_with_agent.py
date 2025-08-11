from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset
from typing import List, Optional
import re

from swebench.harness.utils import extract_minimal_patch, get_repo_file
from swebench.inference.make_datasets.utils import extract_diff


def main(
    dataset_name: str,
    split: str,
    max_instances: int,
    output_path: str,
    model_name: str,
    instance_ids: Optional[List[str]] = None,
    parallel_workers: int = 1,
):
    # Lazy import to ensure local module resolution from project root
    from my_agent import solve_task  # type: ignore

    ds = load_dataset(dataset_name, split=split)
    if instance_ids:
        wanted = set(instance_ids)
        ds = ds.filter(lambda x: x["instance_id"] in wanted, load_from_cache_file=False)
    if max_instances is not None and max_instances > 0:
        ds = ds.select(range(min(max_instances, len(ds))))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def generate_one(item):
        instance_id = item["instance_id"]
        problem_statement = item.get("problem_statement")
        if not problem_statement:
            return None
        try:
            raw = solve_task(problem_statement=problem_statement)
        except Exception as e:
            print(f"Agent error for {instance_id}: {e}")
            raw = ""
        # Clean patch: strip markdown fences, keep only diff, normalize hunks
        text = None
        if isinstance(raw, str):
            text = raw
        else:
            for attr in ("raw", "final_output", "output"):
                if hasattr(raw, attr):
                    try:
                        val = getattr(raw, attr)
                        text = val() if callable(val) else val
                        break
                    except Exception:
                        continue
            if text is None:
                text = str(raw)
        diff_only = extract_diff(text or "") or ""
        cleaned = extract_minimal_patch(diff_only) if diff_only else ""

        # If we got a diff but it may not apply, try a second anchored pass using exact file contents
        def _parse_first_path(d: str) -> Optional[str]:
            # Look for --- a/<path> header
            m = re.search(r"^---\s+a/(.+)$", d, flags=re.MULTILINE)
            return m.group(1).strip() if m else None

        if cleaned:
            path = _parse_first_path(cleaned)
            repo = item.get("repo")
            base_commit = item.get("base_commit")
            if path and repo and base_commit:
                current = get_repo_file(repo, base_commit, path)
                if current:
                    anchored_ps = (
                        f"{problem_statement}\n\n"
                        f"Here is the current content of the file {path} at commit {base_commit} in {repo}.\n"
                        f"Provide ONLY a unified diff relative to this exact content. No markdown fences.\n"
                        f"<file path=\"{path}\">\n{current}\n</file>\n"
                    )
                    try:
                        raw2 = solve_task(problem_statement=anchored_ps)
                        text2 = raw2 if isinstance(raw2, str) else str(raw2)
                        diff2 = extract_diff(text2 or "") or ""
                        cleaned2 = extract_minimal_patch(diff2) if diff2 else ""
                        if cleaned2:
                            cleaned = cleaned2
                    except Exception as e:
                        print(f"Anchored pass failed for {instance_id}: {e}")

        cleaned = cleaned.rstrip("\n") + "\n" if cleaned is not None else ""
        return {
            "instance_id": instance_id,
            "model_name_or_path": model_name,
            "model_patch": cleaned,
        }

    # Serial or simple threaded fan-out
    records: List[dict] = []
    if parallel_workers and parallel_workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=parallel_workers) as ex:
            futures = [ex.submit(generate_one, item) for item in ds]
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
    else:
        for item in ds:
            rec = generate_one(item)
            if rec is not None:
                records.append(rec)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(ds)} predictions to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate SWE-bench predictions using local my_agent.solve_task",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="princeton-nlp/SWE-bench_Lite",
        help="HuggingFace dataset name or local path",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split",
    )
    parser.add_argument(
        "--max_instances",
        type=int,
        default=5,
        help="Maximum instances to generate",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="results/qwen-crewai__SWE-bench_Lite__test.jsonl",
        help="Output JSONL path for predictions",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen-crewai",
        help="Model name string to tag predictions with",
    )
    parser.add_argument(
        "--instance_ids",
        nargs="+",
        type=str,
        default=None,
        help="Optional list of instance_ids to generate",
    )
    parser.add_argument(
        "--parallel_workers",
        type=int,
        default=1,
        help="Number of parallel workers to generate predictions",
    )

    args = parser.parse_args()
    main(**vars(args))


