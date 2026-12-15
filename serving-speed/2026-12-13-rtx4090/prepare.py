"""Build the fixed held-out requests using the tokenizer saved with each adapter."""

import argparse
import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCHMARK = Path(__file__).resolve().parents[2]  # the root of this repository
BASE = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ADAPTERS = {
    "json-extraction": (
        "singhabhishekkk/apprentice-qwen35-4b-lora-jsonextract",
        "a82f455c860ab34bc08573b4211b60f40f7597d4",
        30,
        "0af567223671cb5d39a38eaa6ccabccc72c467cae5cf43e1c412e5093fd0d5f0",
    ),
    "document-type-classification": (
        "singhabhishekkk/apprentice-qwen35-4b-lora-document-types",
        "fb2d453001ab8f1416bf10636e435c1b2ea6395f",
        60,
        "dba4760d7482b337cf579fb4bc865eea72d12d12873bcd06c36a68c9ea2f7d21",
    ),
}
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")


def token_digest(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def download_adapters(out: Path) -> None:
    from huggingface_hub import hf_hub_download

    for task, (repo, revision, _, _) in ADAPTERS.items():
        folder = out / task
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            hf_hub_download(repo, name, revision=revision, token=False, local_dir=folder)
        config = json.loads((folder / "adapter_config.json").read_text())
        if config["base_model_name_or_path"] != BASE or config["r"] != 16:
            raise ValueError(f"Unexpected adapter base or rank for {task}.")


def prepare(benchmark: Path, out: Path) -> None:
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    models = {BASE: BASE_REVISION} | {repo: revision for repo, revision, _, _ in ADAPTERS.values()}
    for repo, revision in models.items():
        info = HfApi().model_info(repo, revision=revision, token=False)
        if info.private or info.gated or info.sha != revision:
            raise ValueError(f"Expected an anonymous public download at {repo}@{revision}.")

    tokenizer_dir = out / "tokenizer"
    tokenizer_hashes: dict[str, str] = {}
    for repo, revision, _, _ in ADAPTERS.values():
        for name in TOKENIZER_FILES:
            path = hf_hub_download(repo, name, revision=revision, token=False)
            data = Path(path).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if name in tokenizer_hashes and tokenizer_hashes[name] != digest:
                raise ValueError(f"The adapter tokenizers differ in {name}.")
            tokenizer_hashes[name] = digest
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            (tokenizer_dir / name).write_bytes(data)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    sources = subprocess.check_output(["git", "-C", str(benchmark), "rev-parse", "HEAD"], text=True)
    manifest: dict[str, Any] = {
        "base": BASE,
        "base_revision": BASE_REVISION,
        "benchmark_commit": sources.strip(),
        "tokenizer_sha256": tokenizer_hashes,
        "tasks": {},
    }
    for task, (repo, revision, count, csv_sha) in ADAPTERS.items():
        csv_path = benchmark / "tasks" / task / "golden.csv"
        if hashlib.sha256(csv_path.read_bytes()).hexdigest() != csv_sha:
            raise ValueError(f"{csv_path} differs from the published rerun data.")
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(enumerate(csv.DictReader(handle), start=1))
        # gepa_optimize.py:182-185. The source CSV already contains the full user text.
        random.Random(42).shuffle(rows)
        held_out = rows[int(len(rows) * 0.7):]
        if len(held_out) != count:
            raise ValueError(f"Expected {count} held-out rows for {task}.")
        largest_gold = max(
            len(tokenizer.encode(row["output"], add_special_tokens=False)) for _, row in held_out
        )
        # rules.md amendment 1: the cap the fine-tune notebooks used when the published scores were made.
        max_tokens = {"json-extraction": 1024, "document-type-classification": 32}[task]
        folder = out / task
        folder.mkdir(parents=True, exist_ok=True)
        longest_prompt = 0
        with (folder / "requests.jsonl").open("w", encoding="utf-8") as handle:
            for index, (row_id, row) in enumerate(held_out):
                # JSON notebook cell 6:15-26. Document types notebook cell 7:16-26.
                messages = [{"role": "user", "content": row["input"]}]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                if not isinstance(prompt, str):
                    raise TypeError("Expected a rendered prompt string.")
                # Mirror the notebooks' tokenizer(text=prompt) default.
                tokens = tokenizer.encode(prompt)
                longest_prompt = max(longest_prompt, len(tokens))
                if index == 0:
                    (folder / "rendered.txt").write_text(prompt, encoding="utf-8")
                row_request = {
                    "row_id": row_id, "messages": messages, "gold": row["output"],
                    "max_tokens": max_tokens, "input_tokens": len(tokens),
                    "prompt_token_sha256": token_digest(tokens),
                }
                handle.write(json.dumps(row_request, ensure_ascii=False) + "\n")
        if longest_prompt + max_tokens > 4096:
            raise ValueError(f"{task} exceeds the notebook context limit (4096).")
        manifest["tasks"][task] = {
            "repo": repo, "revision": revision, "rows": count, "csv_sha256": csv_sha,
            "max_gold_tokens": largest_gold, "max_tokens": max_tokens,
            "max_input_tokens": longest_prompt,
        }
        print(f"{task}: {count} rows, max_gold_tokens={largest_gold}, max_tokens={max_tokens}")
    (out / "data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--out", type=Path, default=HERE / ".prepared")
    parser.add_argument("--download-adapters", type=Path)
    args = parser.parse_args()
    if args.download_adapters:
        download_adapters(args.download_adapters)
    else:
        prepare(args.benchmark, args.out)


if __name__ == "__main__":
    main()
