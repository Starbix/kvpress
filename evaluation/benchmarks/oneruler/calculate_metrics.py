# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

import pandas as pd

# The language-specific word for "none" / "no answer exists", read from each language's niah.txt.
# This is used to score niah_none samples: a correct prediction must contain the none-word.
# We load these lazily from the prompt files rather than hardcoding them.

ONERULER_PROMPT_DIR = (
    Path(__file__).parent / "../../../.." / "MT/OneRuler/OneRuler/data/prompt"
)


def load_none_words(prompt_dir: Path) -> dict[str, str]:
    """
    Load the language-specific 'none' word from each language's niah.txt prompt file.
    Returns a dict mapping language code -> none word (e.g. {"en": "none", "ko": "없음", ...}).
    """
    none_words = {}
    prompt_dir = prompt_dir.resolve()
    if not prompt_dir.exists():
        return none_words
    for lang_dir in prompt_dir.iterdir():
        if not lang_dir.is_dir():
            continue
        niah_file = lang_dir / "niah.txt"
        if not niah_file.exists():
            continue
        try:
            template_dict = json.loads(niah_file.read_text(encoding="utf-8"))
            none_words[lang_dir.name] = template_dict.get("none", "none")
        except Exception:
            pass
    return none_words


# Cache none words at import time (empty if prompt dir not found; falls back to "none")
_NONE_WORDS: dict[str, str] = {}


def _get_none_words() -> dict[str, str]:
    global _NONE_WORDS
    if not _NONE_WORDS:
        _NONE_WORDS = load_none_words(ONERULER_PROMPT_DIR)
        if not _NONE_WORDS:
            # Fallback: English only
            _NONE_WORDS = {"en": "none"}
    return _NONE_WORDS


def string_match_part(preds, refs):
    score = (
        sum(
            [
                max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref])
                for pred, ref in zip(preds, refs)
            ]
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def string_match_all(preds, refs):
    score = (
        sum(
            [
                sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref)
                for pred, ref in zip(preds, refs)
            ]
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def string_match_none(preds: list[str], none_word: str) -> float:
    """
    Score for niah_none: prediction is correct if it contains the language-specific none-word
    (case-insensitive) and does NOT contain any numeric sequence (i.e. no hallucinated numbers).
    Returns a score in [0, 100].
    """
    numeric_pattern = re.compile(r"\d")
    correct = 0
    for pred in preds:
        pred_lower = pred.lower()
        none_word_lower = none_word.lower()
        contains_none = none_word_lower in pred_lower
        contains_number = bool(numeric_pattern.search(pred))
        if contains_none and not contains_number:
            correct += 1
    return round(correct / len(preds) * 100, 2)


def calculate_metrics(df: pd.DataFrame) -> dict:
    scores = {}

    np_pattern = re.compile(r"[\x00-\x1f]")
    df = df.copy()
    df["predicted_answer"] = df["predicted_answer"].apply(
        lambda x: np_pattern.sub("", x.strip()).strip()
    )

    none_words = _get_none_words()

    for task, df_task in df.groupby("task"):
        task_category = str(task).split("_")[0]
        preds = df_task["predicted_answer"].tolist()
        refs = df_task["answer"].tolist()

        if task == "niah_none":
            # Determine the none-word for this batch.
            # If a "language" column is present and all rows share one language, use it.
            # Otherwise fall back to English "none".
            if "language" in df_task.columns:
                langs = df_task["language"].dropna().unique().tolist()
                if len(langs) == 1:
                    none_word = none_words.get(langs[0], "none")
                else:
                    # Mixed languages in one task group — score per language and average.
                    lang_scores = []
                    for lang, df_lang in df_task.groupby("language"):
                        nw = none_words.get(str(lang), "none")
                        lang_preds = df_lang["predicted_answer"].tolist()
                        lang_scores.append(string_match_none(lang_preds, nw))
                    scores[task] = {
                        "string_match": round(sum(lang_scores) / len(lang_scores), 2)
                    }
                    continue
            else:
                none_word = none_words.get("en", "none")
            score = string_match_none(preds, none_word)

        elif task_category == "niah":
            # All non-none niah variants: every answer value must appear in the prediction.
            score = string_match_all(preds, refs)

        elif task_category == "cwe":
            # Common words extraction: every common word must appear in the prediction.
            score = string_match_all(preds, refs)

        else:
            # Fallback for any future tasks.
            score = string_match_all(preds, refs)

        scores[task] = {"string_match": score}

    return scores
