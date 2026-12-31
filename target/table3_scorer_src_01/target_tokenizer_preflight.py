"""Render the development cohort with the actual tokenizer, without loading model weights."""
import argparse
from collections import Counter
from importlib import metadata
import json
from pathlib import Path

from project_metadata import INPUT_SHA, bind_row, load_projection, pinned
from table3_scorer import MAX_INPUT, Protocol, need, read_json, sha, verify_token_assets
from verify_development_inputs import PROJECTION_SHA


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("reference", "v4-inputs", "model", "projection"):
        ap.add_argument("--" + opt, required=True, type=Path)
    args = ap.parse_args()
    frozen_assets = verify_token_assets(args.model)
    protocol = Protocol(args.reference)
    projected = load_projection(args.projection.read_bytes(), PROJECTION_SHA)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True,
                                       trust_remote_code=False, use_fast=True)
    need(tok.is_fast, "historical fast tokenizer absent")
    config = read_json((args.model / "tokenizer_config.json").read_bytes())
    need(isinstance(tok.chat_template, str) and tok.chat_template == config["chat_template"],
         "alternate chat template overrides historical configuration")
    tok.padding_side, tok.clean_up_tokenization_spaces = "left", False
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    judge = protocol.bind_tokenizer(tok)
    counts, stream = Counter(), []
    for line in pinned(args.v4_inputs, INPUT_SHA).splitlines():
        source = read_json(line)
        if source["split"] != "development":
            continue
        fam = projected["cases"][source["case_id"]]["task_family"]
        row = bind_row({**source, "task_family": fam}, projected)
        counts["programs"] += 1
        for item in row["items"]:
            prompt = protocol.prepare(row, item, None, "unused")
            ids = protocol._render(judge, prompt)
            messages = [dict(role="system", content=prompt.system), dict(role="user", content=prompt.user)]
            uncut = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            expected = uncut if len(uncut) <= MAX_INPUT else uncut[:1024] + uncut[-(MAX_INPUT-1024):]
            need(expected == ids, "rendered template or truncation mismatch")
            counts["items"] += 1
            counts["head_tail_truncated"] += len(uncut) > MAX_INPUT
            counts["input_tokens"] += len(ids)
            stream.append([prompt.prompt_sha256, protocol.ref.sha_text(ids)])
    need((counts["programs"], counts["items"]) == (547, 1063), "development cohort drift")
    print(json.dumps(dict(status="TABLE3_TOKENIZER_DEVELOPMENT_VERIFIED", **dict(counts), **frozen_assets,
                          versions={p: metadata.version(p) for p in ("torch", "transformers", "tokenizers", "accelerate")},
                          prompt_token_stream_sha256=protocol.ref.sha_text(stream),
                          chat_template_sha256=sha(tok.chat_template.encode("utf8")), model_calls=0,
                          human_labels_read=False, weights_loaded=False), sort_keys=True))


if __name__ == "__main__":
    main()
