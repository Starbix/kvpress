# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Generates the README.md to upload to the starbix/oneruler HuggingFace dataset repo.

The YAML front matter enumerates all 78 configs (26 languages × 3 context lengths)
so that HuggingFace can resolve each config and its data files correctly.

Usage:
    python hf_dataset_readme_generator.py > HF_README.md
    # Then upload HF_README.md to the root of the starbix/oneruler HF repo as README.md
"""

LANGUAGES = [
    "cs",
    "da",
    "de",
    "en",
    "es",
    "fa",
    "fi",
    "fr",
    "hi",
    "hu",
    "it",
    "ja",
    "ko",
    "nl",
    "no",
    "pl",
    "pt",
    "ru",
    "sr",
    "st",
    "sv",
    "sw",
    "ta",
    "uk",
    "vi",
    "zh",
]

SEQ_LENGTHS = [4096, 8192, 16384]

FEATURES = [
    ("context", "string"),
    ("question", "string"),
    ("answer_prefix", "string"),
    ("answer", None),  # sequence: string
    ("task", "string"),
    ("language", "string"),
    ("max_new_tokens", "int64"),
]


def features_yaml(indent: int) -> str:
    pad = " " * indent
    lines = []
    for name, dtype in FEATURES:
        if dtype is None:
            lines.append(f"{pad}- name: {name}")
            lines.append(f"{pad}  sequence: string")
        else:
            lines.append(f"{pad}- name: {name}")
            lines.append(f"{pad}  dtype: {dtype}")
    return "\n".join(lines)


def build_yaml() -> str:
    sections = []

    # --- dataset_info block ---
    info_entries = []
    for lang in LANGUAGES:
        for length in SEQ_LENGTHS:
            config_name = f"{lang}_{length}"
            entry = f"""\
- config_name: '{config_name}'
  features:
{features_yaml(2)}
  splits:
  - name: test
    num_examples: 3500
"""
            info_entries.append(entry)

    # --- configs block ---
    config_entries = []
    for lang in LANGUAGES:
        for length in SEQ_LENGTHS:
            config_name = f"{lang}_{length}"
            entry = f"""\
- config_name: '{config_name}'
  data_files:
  - split: test
    path: {config_name}/test-*
"""
            config_entries.append(entry)

    yaml_body = (
        "dataset_info:\n"
        + "".join(info_entries)
        + "configs:\n"
        + "".join(config_entries)
    )
    return f"---\n{yaml_body}---"


MARKDOWN_BODY = """\

# starbix/oneruler

A preprocessed, HuggingFace-ready version of the [OneRuler](https://arxiv.org/abs/2503.01996) \
multilingual long-context benchmark, built on top of [RULER](https://arxiv.org/abs/2404.06654).

Each config is named `{language}_{context_length}` (e.g. `en_4096`, `ko_16384`) and contains \
a single `test` split.

## Tasks

| Task | Category | Description |
|------|----------|-------------|
| `niah_single` | Retrieval | Single needle, single key, single query |
| `niah_none` | Retrieval | Query key absent — answer is the language-specific word for "none" |
| `niah_multikey` | Retrieval | 4 needles inserted, 1 queried |
| `niah_multivalue` | Retrieval | 1 key mapped to 4 values, all must be retrieved |
| `niah_multiquery` | Retrieval | 1 needle, 2 simultaneous queries |
| `cwe` | Aggregation | Common words extraction (freq ratio 20:10) |
| `cwe_easy` | Aggregation | Common words extraction (freq ratio 30:3) |

## Languages

26 languages: `cs` `da` `de` `en` `es` `fa` `fi` `fr` `hi` `hu` `it` `ja` `ko` `nl` `no` \
`pl` `pt` `ru` `sr` `st` `sv` `sw` `ta` `uk` `vi` `zh`

## Context lengths

`4096` · `8192` · `16384` tokens (tokenized with `meta-llama/Meta-Llama-3.1-8B`)

## Schema

| Column | Type | Description |
|--------|------|-------------|
| `context` | string | The long context (book excerpt + inserted needles for NIAH, word list for CWE) |
| `question` | string | The question to answer, in the task language |
| `answer_prefix` | string | The answer format prefix shown to the model (NIAH only; empty for CWE) |
| `answer` | list[string] | Ground-truth answer(s) |
| `task` | string | Task name, e.g. `niah_single`, `cwe_easy` |
| `language` | string | ISO 639-1 language code, e.g. `en`, `ko`, `zh` |
| `max_new_tokens` | int | Generation budget (30 for NIAH, 50 for CWE) |

## Usage

```python
from datasets import load_dataset

# Load English, 4096-token context
ds = load_dataset("starbix/oneruler", name="en_4096", split="test")

# Load Korean, 16384-token context
ds = load_dataset("starbix/oneruler", name="ko_16384", split="test")
```

## Citation

```bibtex
@misc{kim2025rulermeasureallbenchmarking,
      title={One ruler to measure them all: Benchmarking multilingual long-context language models},
      author={Yekyung Kim and Jenna Russell and Marzena Karpinska and Mohit Iyyer},
      year={2025},
      eprint={2503.01996},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2503.01996},
}
```
"""


if __name__ == "__main__":
    print(build_yaml())
    print(MARKDOWN_BODY)
