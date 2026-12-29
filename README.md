# CEDG

**Coverage-Aware Reranking with Evidence Dependency Graphs (CEDG)**

CEDG trains a cross-encoder to select documents for multi-hop question answering. A high-ranking document can repeat a fact that another document already establishes. The reranker learns both which documents support individual facts and which combinations cover the premises needed to answer a question.

Supply your own candidates and local model checkpoints. At inference, the trained reranker takes a question and candidate documents and returns their top-ranked indices. Retrieval and answer generation are outside this package.

## How it works

1. **Build the training graph.** A local chat model uses the question, acceptable answers and supporting passages to propose a dependency graph. The validator checks cited text, node references, the answer and the acyclicity of the target's ancestors. It requires at least two distinct fact ancestors. These checks cannot guarantee factual correctness.
2. **Measure document support.** A natural language inference (NLI) classifier scores document passages against fact statements. The support margin is the entailment probability minus the larger of the contradiction and neutral probabilities. A passage contributes only when entailment is at least 0.65, contradiction is at most 0.20 and the margin is at least 0.20. The implementation compares the highest-entailment long-context candidate with selected single and adjacent sentences.
3. **Fine-tune.** The objective combines a reference distribution from the initial reranker, each document's strongest direct support, graph-based coverage and a pairwise preference for higher marginal coverage gain. For the pairwise term, each remaining candidate is evaluated against the same current top k−1 prefix. The graph and NLI model are used only during training.
4. **Rank.** The fine-tuned model scores question–document pairs directly. Scores determine the order, with ties resolved by input order.

## Files

| File | Purpose |
| --- | --- |
| `cedg.py` | Command line, local model loading, training and ranking |
| `graph.py` | Graph prompt, generation and structural checks |
| `support.py` | Passage selection and NLI support matrix |
| `loss.py` | Soft selection, graph coverage and joint loss |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Allowlist for the public source files |
| `README.md` | Usage and model requirements |

## Installation

Use Python 3.10–3.12. The runtime uses PyTorch, Hugging Face Transformers, Safetensors and tokenizer dependencies. Run from this directory in a POSIX shell.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python cedg.py --help
```

Use a PyTorch build compatible with your machine. Each command accepts `--device cpu` or `--device cuda`. CUDA is selected when available. CPU is suitable for small checks. Large chat models require substantial memory. Each model must fit on one device.

## Configure local models

Obtain trusted Transformers checkpoints separately under their respective licenses. Each path must point to a local directory containing model configuration, weights and tokenizer files. Model identifiers below identify compatible model families to obtain separately. Pass filesystem paths to the commands.

| Shell variable | Role | Example checkpoint |
| --- | --- | --- |
| `GRAPH` | Causal language model with a chat template and EOS token | `Qwen/Qwen3-8B` |
| `NLI` | Three-way classifier with a fast tokenizer and explicit entailment, contradiction and neutral labels in `id2label` | `cross-encoder/nli-deberta-v3-base` |
| `BASE` | Cross-encoder with one output logit per question–document pair | `BAAI/bge-reranker-base` |

```bash
GRAPH=../checkpoints/graph
NLI=../checkpoints/nli
BASE=../checkpoints/base
WORK=../work
mkdir -p "$WORK"
```

These are shell shortcuts for the examples. The program uses command-line arguments and loads models locally. It requires no credentials or environment file and has no hosted API client. If you already have a fine-tuned checkpoint, skip directly to **Rank documents**.

## Usage

Use UTF-8 JSON Lines, one object per line. The examples below are fictional and show the interface only. Keep inputs, checkpoints and outputs outside the source directory. Choose a fresh output path for every command.

### Build graphs

Save the following illustrative line as `../work/train.jsonl`. Each training record needs a nonempty question, candidate documents, one or more acceptable answer strings and at least two supporting text strings. Each candidate needs `text` and may include `title`.

```json
{"question":"Which city hosts the maker of Luma?","documents":[{"text":"Luma is made by Nera."},{"text":"Luma is available in blue."},{"text":"Nera is based in Vela."}],"answers":["Vela"],"evidence":["Luma is made by Nera.","Nera is based in Vela."]}
```

```bash
python cedg.py graph --model "$GRAPH" --input "$WORK/train.jsonl" --output "$WORK/graphs.jsonl"
```

The output contains the training fields and a `graph` field with sourced claims, reasoning steps, a target step and a final answer. Failed validation triggers one retry. A second failure produces `"graph": null`. Inspect graph quality before training. Keep this file private because it contains the original text and answers.

### Fine-tune the reranker

```bash
python cedg.py train --model "$BASE" --nli "$NLI" --input "$WORK/graphs.jsonl" --output "$WORK/reranker" --k 2
```

Choose a positive `--k` smaller than the number of candidates in every training record. The training command computes supervision in memory, fixes the initial reranker scores before the first update and runs one shuffled epoch of AdamW. It writes a Transformers checkpoint and tokenizer to the output directory.

- `--weights SUP COV PAIR` controls direct support, coverage and marginal preference. Each defaults to 0.25. The base term has coefficient 1.
- `--lr` defaults to 5e-6, `--accum` to 2 questions, `--batch` to 16 NLI pairs and `--seed` to 42.
- A null graph contributes only the base term. Training stops if no record has a valid graph with positive support. A small example may fail this condition depending on the models.
- The full training input is held in host memory. Candidates for one question are encoded together by the reranker. NLI and reranker inputs are limited to 512 tokens. The graph prompt is truncated at 8192 tokens with up to 1200 additional generated tokens. Use a graph model with adequate context length.

### Rank documents

Save a question and candidates as `../work/query.jsonl`. Only these two fields are used for ranking.

```json
{"question":"Which city hosts the maker of Luma?","documents":[{"text":"Luma is made by Nera."},{"text":"Luma is available in blue."},{"text":"Nera is based in Vela."}]}
```

```bash
python cedg.py rank --model "$WORK/reranker" --input "$WORK/query.jsonl" --output "$WORK/ranked.jsonl" --k 2
```

The output contains one line per question in input order. An illustrative output is

```json
{"indices":[0,2]}
```

Indices are zero-based positions in the original candidate list, ordered by descending score. The example selects the first and third documents. Actual rankings depend on the checkpoint. If k exceeds the candidate count at inference, all candidates are returned.

## License

No public license has been granted for this source code. Request permission from the rights holder before reuse or redistribution. External libraries and model checkpoints retain their own licenses.
