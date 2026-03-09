# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
from datasets import Dataset

# OneRuler only uses niah and cwe (common_words_extraction) task families.
# tokens_to_generate values match OneRuler's synthetic/constants.py.
MAX_NEW_TOKENS = {
    "niah": 30,
    "cwe": 50,
}


def split_input(
    input_text: str, task_category: str, lang: str, prompt_dir: Path
) -> tuple[str, str, str]:
    """
    Split a raw `input` string from the generated .jsonl into (context, question, answer_prefix).

    Strategy: use the language-specific prompt template to find the exact boundary strings
    rather than fragile English-only regexes.

    For niah:
      The template is:  task_template.format(context=...) + question_template + answer_template
      task_template ends with '</text>\n\n' (in English; varies per language), but the
      reliable split point is the start of the question, which begins with the language-specific
      question tag (e.g. '<Question>', '<질문>', '<问题>', etc.).
      We locate this by finding the last occurrence of the question string prefix in input_text.

    For cwe:
      The template is:  preamble + ' {context} ' + suffix
      The context is a numbered word list, so we split on the closing list tag.
    """
    if task_category == "niah":
        template_dict_niah: dict = json.loads(
            (prompt_dir / lang / "niah.txt").read_text(encoding="utf-8")
        )
        type_needle_v = "numbers"
        # The task block ends right where the question starts.
        # question_single and question_multi both start with the same prefix up to the first
        # format placeholder, so we find the last occurrence of the question opening.
        # We try single first, fall back to multi (for niah_multiquery).
        idx = -1
        for query_type in ("single", "multi"):
            q_template: str = template_dict_niah[
                f"question_{query_type}_{type_needle_v}"
            ]
            # Strip up to the first { to get the literal prefix before any placeholder
            literal_prefix = q_template.split("{")[0]
            idx = input_text.rfind(literal_prefix)
            if idx != -1:
                break
        if idx == -1:
            raise ValueError(
                f"Could not find question boundary in input for lang={lang}, task={task_category}"
            )

        context_block = input_text[:idx]

        # Now split question from answer_prefix.
        # answer_prefix starts with template_dict['answer_prefix'] literal (before any placeholder).
        answer_prefix_start: str = template_dict_niah["answer_prefix"].split("{")[0]
        q_block = input_text[idx:]
        ap_idx = q_block.find(answer_prefix_start)
        if ap_idx == -1:
            raise ValueError(
                f"Could not find answer_prefix boundary in input for lang={lang}, task={task_category}"
            )
        question_block = q_block[:ap_idx]
        answer_prefix_block = q_block[ap_idx:]
        return context_block, question_block, answer_prefix_block

    elif task_category == "cwe":
        template_str = (prompt_dir / lang / "cwe.txt").read_text(encoding="utf-8")
        parts = template_str.split("{context}")
        if len(parts) != 2:
            raise ValueError(f"Unexpected cwe.txt format for language '{lang}'")
        preamble = parts[0]  # text before {context}
        suffix = parts[1]  # text after {context} — the question + answer format

        # The context block in the generated input is everything between the preamble and suffix.
        # We find the preamble end to locate where the context starts.
        preamble_stripped = preamble.strip()
        # Find where the preamble ends in the input (use the last few chars as anchor)
        anchor = (
            preamble_stripped[-30:]
            if len(preamble_stripped) >= 30
            else preamble_stripped
        )
        anchor_idx = input_text.find(anchor)
        if anchor_idx == -1:
            raise ValueError(
                f"Could not find preamble anchor in cwe input for lang={lang}"
            )
        context_start = anchor_idx + len(anchor)

        # Find where the suffix begins — use the first non-whitespace chars of the suffix as anchor
        suffix_stripped = suffix.strip()
        suffix_anchor = (
            suffix_stripped[:30] if len(suffix_stripped) >= 30 else suffix_stripped
        )
        suffix_idx = input_text.find(suffix_anchor, context_start)
        if suffix_idx == -1:
            raise ValueError(
                f"Could not find suffix anchor in cwe input for lang={lang}"
            )

        # The context is the numbered word list between the preamble and the suffix.
        context_block = input_text[context_start:suffix_idx].strip()
        # The question is the preamble (instruction header) + the suffix (question + answer format),
        # with the word list removed. There is no separate answer_prefix for cwe.
        preamble_in_input = input_text[:context_start]
        question_block = preamble_in_input.rstrip() + "\n\n" + input_text[suffix_idx:]
        answer_prefix_block = ""
        return context_block, question_block, answer_prefix_block

    else:
        raise ValueError(f"Unknown task category: {task_category!r}")


def get_dataframe(lang_path: Path, lang: str, prompt_dir: Path) -> pd.DataFrame:
    """
    Parse all task .jsonl files under lang_path (which is {data_dir}/{lang}/{context_length}/)
    and return a unified DataFrame with columns:
      context, question, answer_prefix, answer, task, language, max_new_tokens
    """
    assert lang_path.is_dir(), f"Expected a directory, got: {lang_path}"

    df_list = []
    for task_path in sorted(lang_path.glob("**/*.jsonl")):
        task = task_path.parent.stem  # e.g. "niah_single", "cwe_easy"
        task_category = task.split("_")[0]  # "niah" or "cwe"

        if task_category not in MAX_NEW_TOKENS:
            print(
                f"  Skipping unknown task category '{task_category}' (file: {task_path})"
            )
            continue

        df = pd.read_json(task_path, lines=True)

        records = []
        for _, row in df.iterrows():
            try:
                context, question, answer_prefix = split_input(
                    str(row["input"]), task_category, lang, prompt_dir
                )
            except ValueError as e:
                print(
                    f"  WARNING: Could not split input for task={task}, lang={lang}: {e}"
                )
                context, question, answer_prefix = row["input"], "", ""

            records.append(
                {
                    "context": context,
                    "question": question,
                    "answer_prefix": answer_prefix,
                    "answer": row["outputs"],
                    "task": task,
                    "language": lang,
                    "max_new_tokens": MAX_NEW_TOKENS[task_category],
                }
            )

        df_list.append(pd.DataFrame(records))
        print(f"  Loaded {len(records)} samples for task={task}, lang={lang}")

    if not df_list:
        raise ValueError(f"No .jsonl files found under {lang_path}")

    return pd.concat(df_list, ignore_index=True)


if __name__ == "__main__":
    # Root directory produced by generate.sh: data/oneruler/{lang}/{context_length}/{task}/validation.jsonl
    data_dir = Path("data/oneruler")
    # Path to OneRuler prompt templates (needed to split input into context/question/answer_prefix)
    prompt_dir = Path("/Users/cedriclaubacher/ETH/MT/OneRuler/OneRuler/data/prompt")
    repo_id = "starbix/oneruler"

    # Discover all (lang, context_length) pairs from directory structure
    for lang_dir in sorted(data_dir.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name  # e.g. "en", "ko", "zh"

        for length_dir in sorted(lang_dir.iterdir()):
            if not length_dir.is_dir():
                continue
            context_length = length_dir.name  # e.g. "4096", "8192"

            config_name = f"{lang}_{context_length}"
            print(f"Processing config: {config_name}")

            try:
                df = get_dataframe(length_dir, lang, prompt_dir)
                dataset = Dataset.from_pandas(df)
                dataset.push_to_hub(
                    repo_id=repo_id, config_name=config_name, split="test"
                )
                print(f"  Pushed {len(df)} rows to {repo_id} as config '{config_name}'")
            except Exception as e:
                print(f"  ERROR processing {config_name}: {e}")
