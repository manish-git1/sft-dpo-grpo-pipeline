# 02 — Project Architecture & Phase-wise Build Plan

> **Project:** *TinyReasoner* — An end-to-end small-LLM training pipeline: tiny pretraining → SFT → DPO → GRPO (RL with verifiable rewards) → evaluation → quantized deployment.
>
> **Goal for your resume:** *"Built an end-to-end LLM post-training pipeline on a 0.5B-parameter model (SFT → DPO → GRPO), improving GSM8K accuracy from X% → Y% and IFEval from A% → B%, with full evaluation harness, experiment tracking, and a public quantized demo."*
>
> Read **[01_PREREQUISITES.md](01_PREREQUISITES.md)** first.

---

## Table of Contents

1. [Project Scope & Design Decisions](#1-project-scope--design-decisions)
2. [Full System Architecture](#2-full-system-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Tech Stack](#4-tech-stack)
5. [Phase Overview](#5-phase-overview)
6. [Phase 0 — Setup & Foundations](#phase-0--setup--foundations)
7. [Phase 1 — Pretrain a Tiny GPT From Scratch](#phase-1--pretrain-a-tiny-gpt-from-scratch-learning-phase)
8. [Phase 2 — Data Pipeline](#phase-2--data-pipeline)
9. [Phase 3 — Evaluation Harness & Baselines](#phase-3--evaluation-harness--baselines)
10. [Phase 4 — Supervised Fine-Tuning (SFT)](#phase-4--supervised-fine-tuning-sft)
11. [Phase 5 — Preference Optimization (DPO)](#phase-5--preference-optimization-dpo)
12. [Phase 6 — RL with Verifiable Rewards (GRPO)](#phase-6--rl-with-verifiable-rewards-grpo)
13. [Phase 7 — Optimization, Quantization & Deployment](#phase-7--optimization-quantization--deployment)
14. [Phase 8 — Documentation, Report & Showcase](#phase-8--documentation-report--showcase)
15. [Cross-cutting Concerns](#15-cross-cutting-concerns)
16. [Risks & Mitigations](#16-risks--mitigations)
17. [Stretch Goals](#17-stretch-goals)
18. [Final Deliverables Checklist](#18-final-deliverables-checklist)

---

## 1. Project Scope & Design Decisions

### 1.1 What we're building
A **reproducible pipeline** that takes a small **base** (non-chat) language model and turns it into a helpful assistant that is **measurably better at math reasoning**, documenting every stage.

### 1.2 Why math reasoning as the focus domain?
| Reason | Explanation |
|---|---|
| **Verifiable** | Answers can be checked by a program → enables GRPO without a reward model |
| **Clear metric** | GSM8K accuracy is a single, well-known number → great for a resume line |
| **Shows reasoning** | Chain-of-thought gets visibly better after RL — great for demos/blogs |
| **Cheap** | Small models + short answers = affordable compute |

We still include general instruction data so the model remains a usable assistant (and we measure "alignment tax").

### 1.3 Key design decisions

| Decision | Choice | Why / Alternatives |
|---|---|---|
| Base model | **Qwen2.5-0.5B (base)** *or* **SmolLM2-360M (base)** | Small enough for free/cheap GPUs; strong for size; open license. Check the Hub for newer small base models — the pipeline is model-agnostic. |
| Start from base, not instruct | Yes | So *you* do the post-training and the improvement is yours |
| Training library | Hugging Face **TRL** (+ PEFT, Accelerate) | Industry standard, supports SFT/DPO/GRPO |
| Fine-tuning mode | Full FT on ≤0.5B if GPU ≥ 24 GB; else **LoRA/QLoRA** | Compare both as an experiment |
| Tiny pretraining | Own nanoGPT-style implementation on TinyStories | Learn fundamentals; not part of the main model lineage |
| Tracking | Weights & Biases | Free for personal use, great charts |
| Eval | Custom GSM8K evaluator + `lm-evaluation-harness` + IFEval + vibe-check set | Mix of custom & standard |
| Serving | vLLM (GPU) + GGUF/llama.cpp (CPU) + Gradio on HF Spaces | Shows deployment skills |
| Config | YAML files per run | Reproducibility |

### 1.4 Out of scope
- Pretraining a competitive model from scratch (needs thousands of GPU-hours)
- Multi-node distributed training
- Human preference data collection (we use open datasets + programmatic signals)

---

## 2. Full System Architecture

### 2.1 High-level pipeline

```mermaid
flowchart LR
    subgraph L["Learning Track (Phase 1)"]
        TS[(TinyStories)] --> TOK[Train BPE tokenizer] --> NG[Tiny GPT<br/>from scratch] --> TSM[Tiny model +<br/>loss curves]
    end

    subgraph D["Data Layer (Phase 2)"]
        RAW[(HF Hub datasets)] --> CLEAN[Clean / Filter / Dedup<br/>Decontaminate] --> FMT[Format to chat<br/>template] --> SPLITS[(SFT / DPO / RL<br/>datasets on Hub)]
    end

    subgraph T["Training Layer"]
        BASE[Base model<br/>Qwen2.5-0.5B] --> SFT[Phase 4<br/>SFT] --> DPO[Phase 5<br/>DPO] --> GRPO[Phase 6<br/>GRPO]
    end

    subgraph E["Evaluation Layer (Phase 3)"]
        EV[Eval harness:<br/>GSM8K · IFEval · MMLU · vibe set]
    end

    subgraph S["Serving Layer (Phase 7)"]
        MERGE[Merge adapters] --> Q[Quantize<br/>GGUF / AWQ] --> SERVE[vLLM API /<br/>llama.cpp] --> UI[Gradio demo<br/>HF Space]
    end

    SPLITS --> SFT
    SPLITS --> DPO
    SPLITS --> GRPO
    BASE -. baseline .-> EV
    SFT -.-> EV
    DPO -.-> EV
    GRPO -.-> EV
    GRPO --> MERGE
    EV --> REP[Phase 8<br/>Report · Blog · Model card]
    W[(W&B<br/>Experiment tracking)] --- T
    W --- E
```

### 2.2 Layered view

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                       PRESENTATION LAYER (Phase 7–8)                             │
│   Gradio demo (HF Spaces) · README · Blog series · Model card · Results report   │
├─────────────────────────────────────────────────────────────────────────────────┤
│                           SERVING LAYER (Phase 7)                                │
│   Merge LoRA → Quantize (GGUF / AWQ) → vLLM OpenAI-compatible API / llama.cpp    │
├─────────────────────────────────────────────────────────────────────────────────┤
│                         EVALUATION LAYER (Phase 3)                               │
│   GSM8K (exact match) · IFEval · MMLU/ARC (lm-eval-harness) · LLM-judge (opt.)   │
│   Vibe-check prompts · Regression comparison table across checkpoints            │
├─────────────────────────────────────────────────────────────────────────────────┤
│                          TRAINING LAYER (Phases 4–6)                             │
│   SFTTrainer ──▶ DPOTrainer ──▶ GRPOTrainer (+ reward functions)                 │
│   PEFT (LoRA/QLoRA) · Accelerate · bitsandbytes · gradient checkpointing         │
├─────────────────────────────────────────────────────────────────────────────────┤
│                             DATA LAYER (Phase 2)                                 │
│   Download → Clean → Dedup → Decontaminate → Chat-format → Tokenize-check → Push │
├─────────────────────────────────────────────────────────────────────────────────┤
│                         INFRASTRUCTURE LAYER (Phase 0)                           │
│   GitHub · HF Hub (models/datasets) · W&B · YAML configs · Colab/Kaggle/cloud GPU│
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.3 Model lineage (what checkpoint comes from where)

```
Qwen2.5-0.5B (base)  ──eval──▶  baseline scores
        │
        ▼  SFT  (general + math CoT data)
tinyreasoner-0.5b-sft  ──eval──▶  scores
        │
        ▼  DPO  (preference pairs; reference = SFT model)
tinyreasoner-0.5b-dpo  ──eval──▶  scores
        │
        ▼  GRPO (GSM8K train prompts + correctness/format rewards; reference = DPO model)
tinyreasoner-0.5b-grpo ──eval──▶  scores   ◀── final model
        │
        ▼  merge + quantize
tinyreasoner-0.5b-grpo-GGUF (Q4_K_M, Q8_0)  ──eval──▶  quantization impact
```

> 💡 **Ablation idea:** also run `SFT → GRPO` (skipping DPO) and compare. "Does DPO help before RL?" is a great question to answer in your blog.

---

## 3. Repository Structure

```
tinyreasoner/
├── README.md                     # Overview, results table, how to reproduce
├── 01_PREREQUISITES.md
├── 02_ARCHITECTURE.md
├── requirements.txt              # PINNED versions
├── .env.example                  # HF_TOKEN=, WANDB_API_KEY=  (never commit .env)
├── .gitignore                    # outputs/, checkpoints/, .env, wandb/
├── Makefile                      # make data / make sft / make eval ...
│
├── configs/
│   ├── pretrain_tiny.yaml
│   ├── sft.yaml
│   ├── dpo.yaml
│   ├── grpo.yaml
│   └── eval.yaml
│
├── src/
│   ├── tiny_gpt/                 # Phase 1: from-scratch implementation
│   │   ├── tokenizer.py          #   BPE tokenizer (or wrapper)
│   │   ├── model.py              #   GPT: attention, MLP, blocks
│   │   ├── train.py              #   hand-written training loop
│   │   └── sample.py
│   ├── data/                     # Phase 2
│   │   ├── download.py
│   │   ├── clean.py
│   │   ├── dedup.py
│   │   ├── decontaminate.py
│   │   ├── format_chat.py
│   │   └── build_mixture.py
│   ├── train/                    # Phases 4–6
│   │   ├── sft.py
│   │   ├── dpo.py
│   │   ├── grpo.py
│   │   └── rewards.py            #   reward functions for GRPO
│   ├── eval/                     # Phase 3
│   │   ├── gsm8k_eval.py
│   │   ├── answer_extraction.py
│   │   ├── run_lm_eval.sh
│   │   ├── vibe_check.py
│   │   └── compare.py            #   builds results table + charts
│   ├── serve/                    # Phase 7
│   │   ├── merge_lora.py
│   │   ├── quantize.sh
│   │   ├── api.py
│   │   └── app.py                #   Gradio demo
│   └── utils/
│       ├── config.py
│       ├── logging.py
│       └── seed.py
│
├── tests/
│   ├── test_answer_extraction.py
│   ├── test_rewards.py
│   └── test_format_chat.py
│
├── notebooks/                    # exploration only
│   ├── 01_explore_tokenizer.ipynb
│   └── 02_inspect_datasets.ipynb
│
├── results/
│   ├── results.csv               # one row per (checkpoint, benchmark)
│   ├── charts/
│   └── generations/              # saved sample outputs per stage
│
└── docs/
    ├── EXPERIMENTS.md            # every run, incl. failures
    ├── learning-log/
    ├── paper-notes/
    └── blog/
```

---

## 4. Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| DL framework | PyTorch |
| Models & data | `transformers`, `datasets`, `huggingface_hub`, `tokenizers` |
| Post-training | `trl` (SFT/DPO/GRPO), `peft`, `accelerate`, `bitsandbytes` |
| Fast generation | `vllm` (eval + GRPO rollouts, needs a supported GPU) |
| Evaluation | custom scripts, `lm-evaluation-harness`, IFEval |
| Tracking | `wandb` |
| Deployment | `llama.cpp` (GGUF), `vllm serve`, `gradio`, HF Spaces |
| Quality | `pytest`, `ruff`, `pre-commit` |

> ⚠️ TRL / vLLM APIs change often. Pin versions that work together and note them in the README.

---

## 5. Phase Overview

```mermaid
gantt
    title TinyReasoner — ~10 week plan
    dateFormat  YYYY-MM-DD
    section Foundations
    Phase 0 Setup                 :p0, 2026-12-08, 5d
    Phase 1 Tiny GPT pretrain     :p1, after p0, 10d
    section Data & Eval
    Phase 2 Data pipeline         :p2, after p1, 7d
    Phase 3 Eval harness          :p3, after p2, 5d
    section Post-training
    Phase 4 SFT                   :p4, after p3, 9d
    Phase 5 DPO                   :p5, after p4, 7d
    Phase 6 GRPO                  :p6, after p5, 10d
    section Ship
    Phase 7 Deploy                :p7, after p6, 5d
    Phase 8 Docs & showcase       :p8, after p7, 6d
```

| Phase | Name | Main output | Est. compute |
|---|---|---|---|
| 0 | Setup & Foundations | Repo, accounts, env, smoke test | CPU |
| 1 | Tiny GPT from scratch | 10–30M param model on TinyStories + blog | ~1–3 h T4 |
| 2 | Data pipeline | Clean SFT/DPO/RL datasets on HF Hub | CPU |
| 3 | Eval harness | Baseline scores of base model | ~1–2 h T4 |
| 4 | SFT | `tinyreasoner-sft` + ablations | ~3–10 h GPU |
| 5 | DPO | `tinyreasoner-dpo` | ~2–6 h GPU |
| 6 | GRPO | `tinyreasoner-grpo` | ~6–20 h GPU (24 GB+ recommended) |
| 7 | Deploy | GGUF + API + Gradio Space | CPU / small GPU |
| 8 | Docs | Report, blog, model card, resume bullets | — |

**Rule:** Phase 3 (eval) is built **before** training. You can't claim improvement without a baseline.

---

## Phase 0 — Setup & Foundations

### Goal
A working, reproducible environment where you can load a model, generate text, and log to W&B.

### Architecture

```
 Local laptop (VS Code)  ──git push──▶  GitHub repo
        │                                    │
        │ develop code                       │ git clone
        ▼                                    ▼
   small CPU tests                  GPU machine (Colab / Kaggle / cloud)
                                             │
                     ┌───────────────────────┼─────────────────────────┐
                     ▼                       ▼                         ▼
              HF Hub (pull models,    W&B (log metrics)        HF Hub (push checkpoints
              datasets)                                         & datasets)
```

### Tasks
1. Create GitHub repo with the structure in §3; add `.gitignore`, `.env.example`, `README.md`.
2. Create accounts: Hugging Face (+ write token), Weights & Biases.
3. Create a virtual env, install pinned `requirements.txt`.
4. Write `utils/config.py` (load YAML → dataclass) and `utils/seed.py`.
5. **Smoke test script:** load the base model + tokenizer, generate from 3 prompts, log a W&B table. Run it on Colab/Kaggle.
6. Print and study the model's `config.json` and parameter count.
7. Start `docs/learning-log/` and `docs/EXPERIMENTS.md`.

### Deliverables
- [ ] Repo skeleton pushed
- [ ] Smoke test runs on a GPU, W&B run visible
- [ ] Learning-log entry: *"Anatomy of a 0.5B model: where the parameters live"*

### What you'll learn
Environment management, HF Hub, `generate()`, model config, why a **base** model doesn't follow instructions (see it yourself!).

---

## Phase 1 — Pretrain a Tiny GPT From Scratch (Learning Phase)

### Goal
Implement and pretrain a small GPT yourself so you deeply understand what the libraries do later. **This is not the model you post-train** — it's your foundation and your first blog post.

### Architecture

```mermaid
flowchart LR
    A[(TinyStories<br/>text)] --> B[Train BPE tokenizer<br/>vocab ~4–8k]
    B --> C[Tokenize + pack into<br/>fixed-length blocks<br/>save as .bin uint16]
    C --> D[DataLoader<br/>random block sampling]
    D --> E[GPT model<br/>~6 layers, d=384, 6 heads]
    E --> F[Cross-entropy loss<br/>next-token]
    F --> G[AdamW + warmup +<br/>cosine LR, grad clip]
    G --> E
    E --> H[Checkpoints]
    H --> I[Sampling script<br/>temp / top-k]
    F --> J[(W&B: train/val loss,<br/>perplexity, LR, grad-norm)]
```

**Model internals you implement in `model.py`:**

```
GPT
 ├── token_embedding  (vocab × d)
 ├── position (learned or RoPE)
 ├── N × Block
 │     ├── LayerNorm/RMSNorm
 │     ├── CausalSelfAttention (multi-head, causal mask)
 │     ├── LayerNorm/RMSNorm
 │     └── MLP (d → 4d → d, GELU)   + residuals
 ├── final norm
 └── lm_head (tied with token_embedding)
```

### Tasks
1. Train (or use) a BPE tokenizer on TinyStories.
2. Implement `model.py` (follow Karpathy's nanoGPT / Raschka's book, but **type it yourself** and comment every line).
3. Write `train.py`: hand-written loop with AdamW, warmup + cosine schedule, grad clipping, mixed precision, periodic val loss, checkpointing.
4. Train a ~10–30M param model (fits easily on a T4).
5. Sample stories at different temperatures.
6. **Experiments (pick 2–3):** vary depth/width; learned positions vs RoPE; with/without weight tying; LR sweep.

### Metrics
Train/val loss, perplexity, tokens/sec, sample quality.

### Deliverables
- [ ] Working from-scratch GPT code with tests for shapes
- [ ] Loss curves + sample generations
- [ ] Blog Part 1: *"I pretrained a tiny GPT from scratch — here's what I learned"*

### What you'll learn
Attention, causal masking, tokenization, the training loop, LR schedules, mixed precision, what loss curves look like when things go right/wrong.

---

## Phase 2 — Data Pipeline

### Goal
Produce clean, formatted, decontaminated datasets for SFT, DPO, and GRPO, versioned on the HF Hub.

### Architecture

```mermaid
flowchart TD
    subgraph Sources
        S1[(General instruction data<br/>e.g. smol-smoltalk / Tülu 3 SFT mix subset)]
        S2[(Math CoT data<br/>e.g. GSM8K train, MetaMathQA subset)]
        S3[(Preference data<br/>e.g. UltraFeedback binarized)]
        S4[(RL prompts<br/>GSM8K train questions + answers)]
    end

    S1 & S2 --> C1[Clean: drop empty / too long /<br/>non-English / broken]
    S3 --> C2[Clean pairs: chosen ≠ rejected,<br/>length filter]
    S4 --> C3[Extract numeric gold answer]

    C1 --> DD[Exact + near dedup<br/>hash / MinHash]
    DD --> DC[Decontaminate vs<br/>GSM8K test, IFEval, MMLU<br/>n-gram overlap]
    C2 --> DC
    C3 --> DC

    DC --> F[Convert to messages format<br/>role/content]
    F --> V[Validate: apply chat template,<br/>token-length histogram,<br/>manual inspection of 50 samples]
    V --> O1[(sft_mix_v1)]
    V --> O2[(dpo_pairs_v1)]
    V --> O3[(rl_prompts_v1)]
    O1 & O2 & O3 --> HUB[Push to HF Hub<br/>+ dataset card]
```

### Data schemas

```jsonc
// SFT
{"messages": [
  {"role": "system", "content": "You are a helpful assistant..."},
  {"role": "user", "content": "Natalia sold clips to 48 friends..."},
  {"role": "assistant", "content": "Let's think step by step... <answer>72</answer>"}
]}

// DPO
{"prompt":   [{"role": "user", "content": "..."}],
 "chosen":   [{"role": "assistant", "content": "good answer"}],
 "rejected": [{"role": "assistant", "content": "worse answer"}]}

// GRPO
{"prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "question"}],
 "answer": "72"}
```

### Design notes
- **Output format convention:** decide one now, e.g. reasoning followed by `<answer>…</answer>`. SFT teaches it, GRPO rewards it, eval parses it. Consistency across phases is crucial.
- **Mixture:** e.g. ~60% general / ~40% math to start; this ratio is itself an experiment.
- **Size:** start small (10–30k SFT examples). Quality > quantity.
- **Decontamination:** check 13-gram (or similar) overlap between training data and every test set you report.

### Tasks
1. Write `download.py`, `clean.py`, `dedup.py`, `decontaminate.py`, `format_chat.py`, `build_mixture.py`.
2. Unit tests for formatting and answer extraction.
3. Plot token-length distribution → choose `max_seq_length`.
4. Manually read 50 random samples from each dataset (**do not skip**).
5. Push datasets with dataset cards (sources, licenses, filtering steps, stats).

### Deliverables
- [ ] 3 versioned datasets on HF Hub
- [ ] Data stats report (counts before/after each filter, length histograms)
- [ ] Learning-log: *"Chat templates and why loss masking matters"*

---

## Phase 3 — Evaluation Harness & Baselines

### Goal
A single command that evaluates **any** checkpoint on all benchmarks and appends to `results.csv`. Run it on the **base model** first.

### Architecture

```mermaid
flowchart LR
    CK[Checkpoint<br/>HF repo or local path] --> R{eval runner<br/>eval.yaml}
    R --> G1[GSM8K test<br/>vLLM greedy gen<br/>→ extract answer<br/>→ exact match]
    R --> G2[IFEval<br/>instruction-following<br/>verifiable checks]
    R --> G3[lm-eval-harness<br/>MMLU / ARC / HellaSwag<br/>general-knowledge regression]
    R --> G4[Vibe-check set<br/>~20 fixed prompts<br/>saved generations]
    R --> G5[Optional:<br/>LLM-as-judge win rate]
    G1 & G2 & G3 & G5 --> CSV[(results.csv)]
    G4 --> GEN[(results/generations/)]
    CSV --> CMP[compare.py → tables + bar charts]
    CSV --> WB[(W&B)]
```

### Key components
- **`answer_extraction.py`** — parse `<answer>…</answer>`, fallback to "last number in text"; normalize (commas, `$`, decimals). **Unit-test this heavily** — a buggy parser invalidates every result.
- **Consistent generation settings** across checkpoints: same prompt format, greedy decoding (temperature 0), same `max_new_tokens`.
- **Base model needs few-shot prompting** (it can't chat yet); instruct checkpoints use the chat template with 0-shot. Document this clearly.
- Report **mean ± standard error** where possible (GSM8K test has 1,319 problems → ±~1.3% std. error at ~50% accuracy). Small differences may be noise.

### Results table format (`results.csv`)

| checkpoint | gsm8k | ifeval | mmlu | arc_c | notes |
|---|---|---|---|---|---|
| base (8-shot) | — | — | — | — | baseline |
| sft | — | — | — | — | |
| dpo | — | — | — | — | |
| grpo | — | — | — | — | |
| official instruct (reference) | — | — | — | — | upper reference |

> Including the model vendor's own official *Instruct* version as a reference row is honest and gives context.

### Deliverables
- [ ] `make eval CKPT=...` works end-to-end
- [ ] Baseline numbers for the base model (+ official instruct as reference)
- [ ] Tests for answer extraction
- [ ] Learning-log: *"Why LLM evaluation is harder than it looks"*

---

## Phase 4 — Supervised Fine-Tuning (SFT)

### Goal
Turn the base model into an instruction-following assistant that writes step-by-step math solutions in your `<answer>` format.

### Architecture

```mermaid
flowchart LR
    D[(sft_mix_v1)] --> CT[Apply chat template<br/>+ tokenize]
    CT --> M[Build labels:<br/>prompt tokens = -100<br/>assistant tokens = ids<br/>assistant-only loss]
    M --> PK[Packing / padding<br/>max_seq_len]
    BM[Base model<br/>bf16/fp16] --> P{Full FT<br/>or LoRA?}
    P -->|Full FT| TR
    P -->|LoRA / QLoRA| AD[PEFT adapters<br/>r, alpha, target_modules] --> TR
    PK --> TR[SFTTrainer<br/>AdamW · warmup+cosine<br/>grad accum · grad ckpt]
    TR --> CKP[(Checkpoints)]
    TR --> WB[(W&B: loss, lr,<br/>grad_norm)]
    CKP --> EV[Phase 3 eval]
    EV --> HUB[(Push best to Hub:<br/>tinyreasoner-sft)]
```

### What happens inside one training example

```
Tokens : <|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n2+3=5. <answer>5</answer><|im_end|>
Labels :  -100  -100  -100  ...  -100  -100  -100  -100  -100  -100  -100 ... [2][+][3][=][5]... [<|im_end|>]
                     └────────── prompt: no loss ──────────┘          └──── response: loss ────┘
```
*Note the EOS/`<|im_end|>` token IS in the labels — that's how the model learns to stop.*

### Starting hyperparameters (tune from here)

| Param | Full FT (0.5B) | LoRA |
|---|---|---|
| learning rate | 1e-5 – 2e-5 | 1e-4 – 2e-4 |
| epochs | 2–3 | 2–3 |
| effective batch size | 32–128 | 32–128 |
| warmup | ~3–5% of steps | same |
| scheduler | cosine | cosine |
| max_seq_len | from Phase 2 histogram (e.g. 1024–2048) | same |
| LoRA r / alpha | — | 16 / 32, all linear layers |
| precision | bf16 (fp16 on T4) | same |

### Experiments (ablations to run & document)
1. **Full FT vs LoRA vs QLoRA** — quality, memory, time.
2. **Learning rate sweep** (3 values).
3. **Data mixture**: math-only vs general-only vs mixed → effect on GSM8K and IFEval.
4. **Assistant-only loss vs full-sequence loss.**
5. Data size: 5k vs 20k examples.

### Debugging checklist
- Decode one batch back to text and print labels — confirm masking.
- Loss should start around the base model's loss on this data and drop smoothly; a spike → lower LR / check data.
- Generations never end → EOS missing from labels or wrong chat template.
- Eval drops on MMLU → forgetting; lower LR / fewer epochs / more general data.

### Deliverables
- [ ] `tinyreasoner-0.5b-sft` on HF Hub
- [ ] Ablation table in `EXPERIMENTS.md`
- [ ] Blog Part 2: *"SFT from scratch: turning a base model into an assistant"*

---

## Phase 5 — Preference Optimization (DPO)

### Goal
Align the SFT model toward better, preferred responses (helpfulness, clarity, correctness).

### Architecture

```mermaid
flowchart TB
    SFTM[SFT model] --> POL[Policy πθ<br/>trainable]
    SFTM --> REF[Reference π_ref<br/>frozen copy]
    D[(dpo_pairs: prompt,<br/>chosen, rejected)] --> B[Batch]
    B --> POL
    B --> REF
    POL --> LP1[log πθ chosen<br/>log πθ rejected]
    REF --> LP2[log π_ref chosen<br/>log π_ref rejected]
    LP1 & LP2 --> L["DPO loss<br/>−log σ(β·[(Δchosen) − (Δrejected)])"]
    L --> POL
    L --> WB[(W&B: rewards/chosen,<br/>rewards/rejected, margins,<br/>accuracies)]
    POL --> OUT[(tinyreasoner-dpo)]
```
*With LoRA, the reference model is just the base weights with adapters disabled → no second copy in memory.*

### Two data strategies (do both as an experiment)
**A. Off-policy (easy):** Use an open preference dataset (e.g. UltraFeedback binarized).

**B. On-policy, self-generated (more impressive):**
```
For each GSM8K-train prompt:
   SFT model samples N=4–8 answers (temperature ~0.8)
   → check correctness programmatically
   → chosen = a correct answer, rejected = an incorrect one
   → keep prompts that have at least one of each
```
This creates math-specific preference data from *your own model* — a great talking point in interviews.

### Starting hyperparameters
| Param | Value |
|---|---|
| β | 0.1 (try 0.05, 0.1, 0.3) |
| learning rate | ~5e-7 – 1e-6 full FT; ~5e-6 – 5e-5 LoRA |
| epochs | 1–2 |
| max length | same as SFT |

### What to monitor
- `rewards/accuracies` ↑ (chosen beats rejected), `rewards/margins` ↑.
- Watch for **length exploitation** (responses getting much longer) — log mean response length.
- Re-run full eval: did GSM8K/IFEval go up? Did MMLU drop?

### Deliverables
- [ ] `tinyreasoner-0.5b-dpo` on Hub
- [ ] Off-policy vs on-policy comparison
- [ ] Learning-log: *"DPO explained: the reward model hiding inside your LM"*
- [ ] Blog Part 3

---

## Phase 6 — RL with Verifiable Rewards (GRPO)

### Goal
Use reinforcement learning with **programmatic rewards** to improve math reasoning accuracy — the headline result of the project.

### Architecture

```mermaid
flowchart TB
    P[(rl_prompts:<br/>question + gold answer)] --> S[Sample batch of prompts]
    S --> GEN["Rollouts: policy generates<br/>G completions per prompt<br/>(vLLM for speed)"]
    POL[Policy πθ<br/>init = DPO model] --> GEN
    subgraph RWF[Reward functions — rewards.py]
        R1[correctness: +1 if extracted<br/>answer == gold]
        R2[format: +0.x if exactly one<br/>well-formed answer tag]
        R3[optional: length penalty /<br/>no-gibberish check]
    end
    GEN --> R1 & R2 & R3
    R1 & R2 & R3 --> ADV["Group-relative advantage<br/>Aᵢ = (rᵢ − mean(r)) / std(r)"]
    ADV --> LOSS[Clipped policy-gradient loss<br/>+ β·KL to reference]
    REF[Reference π_ref<br/>frozen DPO model] --> LOSS
    LOSS --> POL
    LOSS --> WB[(W&B: mean reward, reward std,<br/>KL, completion length,<br/>% correct, sample rollouts)]
    POL --> CK[(Checkpoints)] --> EV[Phase 3 eval]
```

### One GRPO step, concretely

```
Prompt: "A baker has 3 trays of 12 cookies and sells 20. How many left?"   gold = 16

  completion 1 → "... <answer>16</answer>"   correct=1  format=0.2  → r=1.2
  completion 2 → "... <answer>14</answer>"   correct=0  format=0.2  → r=0.2
  completion 3 → "... 16"                    correct=1  format=0    → r=1.0
  completion 4 → "... <answer>36</answer>"   correct=0  format=0.2  → r=0.2

  mean = 0.65, std ≈ 0.50
  advantages ≈ [+1.1, −0.9, +0.7, −0.9]
  → push UP probability of completions 1 & 3, push DOWN 2 & 4
```

### Reward function design (`rewards.py`)
```python
def correctness_reward(completions, answer, **kw) -> list[float]:
    # extract <answer>..</answer> → normalize → compare with gold → 1.0 / 0.0

def format_reward(completions, **kw) -> list[float]:
    # exactly one <answer> tag, non-empty reasoning before it → small bonus (e.g. 0.2)
```
- **Unit-test reward functions** with hand-written good/bad/adversarial completions.
- Guard against **reward hacking**: only accept *one* answer tag; don't give credit if multiple different numbers are in the tag; cap length.

### Starting hyperparameters
| Param | Value |
|---|---|
| group size G (num_generations) | 8 (4 if memory-limited) |
| max completion length | 256–512 tokens |
| temperature (rollouts) | ~0.7–1.0 |
| learning rate | ~1e-6 full FT; ~1e-5 – 5e-5 LoRA |
| KL β | small (e.g. 0.0–0.04); experiment |
| prompts | GSM8K train (~7.5k); filter out ones the model *always* or *never* solves (zero advantage → no learning signal) |

### Compute notes
- Generation is the bottleneck. A 24 GB GPU (e.g. RTX 4090 / A10 / L4) with vLLM-backed generation makes this practical; on a T4, use LoRA, G=4, short completions, and fewer steps.
- Start with a **10-step debug run** to check rewards are non-zero and logs look sane before renting hours of GPU time.

### What to monitor & expect
- Mean reward should trend up; reward std should not collapse to 0 early.
- Completion length often changes (sometimes grows as reasoning lengthens) — track and discuss.
- Periodically **read rollouts** — this is where you catch reward hacking.
- Final check: GSM8K up, MMLU/IFEval not badly down.

### Deliverables
- [ ] `tinyreasoner-0.5b-grpo` on Hub
- [ ] Reward-curve charts + before/after example rollouts
- [ ] Ablation: SFT→GRPO vs SFT→DPO→GRPO; with vs without format reward; KL β values
- [ ] Blog Part 4: *"Teaching a 0.5B model to reason better with GRPO"*

---

## Phase 7 — Optimization, Quantization & Deployment

### Goal
Make the final model usable by anyone: a quantized model, an API, and a public demo.

### Architecture

```mermaid
flowchart LR
    G[GRPO checkpoint<br/>+ LoRA adapters] --> MG[merge_lora.py<br/>merge_and_unload]
    MG --> FP[(Merged bf16 model<br/>HF Hub)]
    FP --> GG[llama.cpp convert<br/>→ GGUF Q8_0 / Q4_K_M]
    FP --> AW[Optional: AWQ/GPTQ<br/>4-bit for GPU]
    GG --> EVQ[Re-run GSM8K on<br/>quantized models]
    AW --> EVQ
    FP --> VL[vllm serve<br/>OpenAI-compatible API]
    GG --> OL[llama.cpp / Ollama<br/>local CPU inference]
    FP --> APP[Gradio app.py<br/>chat UI + 'show reasoning' toggle]
    APP --> SP[(HF Space<br/>public demo)]
    VL --> BM[Benchmark: latency,<br/>tokens/sec, memory]
```

### Tasks
1. Merge adapters; push merged model with a full **model card**.
2. Convert to GGUF (Q8_0, Q4_K_M); measure size and GSM8K drop.
3. Serve with vLLM; measure throughput & latency (single + batched).
4. Build Gradio chat app (streaming, example prompts, base vs SFT vs GRPO side-by-side comparison tab — very demo-friendly).
5. Deploy to a Hugging Face Space (CPU Space + GGUF works for small models).

### Quantization comparison table (example layout)
| Format | Size | GSM8K | Tokens/sec (CPU) |
|---|---|---|---|
| bf16 | ~1 GB | — | — |
| Q8_0 | — | — | — |
| Q4_K_M | — | — | — |

### Deliverables
- [ ] Final model + GGUF on Hub with model card
- [ ] Live Gradio Space link
- [ ] Learning-log: *"Quantization: what we lose and what we gain"*

---

## Phase 8 — Documentation, Report & Showcase

### Goal
Package everything so a recruiter understands it in 30 seconds and an engineer can reproduce it in a day.

### Artifacts
```
README.md
 ├── One-paragraph summary + demo GIF + Space link
 ├── Results table (base → SFT → DPO → GRPO) + bar chart
 ├── Architecture diagram (from this doc)
 ├── How to reproduce (make data / make sft / make dpo / make grpo / make eval)
 ├── Key learnings & failed experiments
 └── Links: blog series, HF models/datasets, W&B report
```
- **W&B Report** with the key charts.
- **Technical report** (`docs/REPORT.md`, 4–8 pages): motivation, setup, data, methods, results, ablations, limitations, future work.
- **Blog series** (5 parts: Tiny GPT, SFT, DPO, GRPO, Deployment) — cross-post on LinkedIn with one chart each.
- **Model & dataset cards** on HF Hub.

### Resume bullet templates (fill with your real numbers)
- *Built an end-to-end LLM post-training pipeline (SFT → DPO → GRPO) for a 0.5B-parameter model using PyTorch, Hugging Face TRL and PEFT; improved GSM8K accuracy from **X%** to **Y%** while keeping MMLU within **Z** points of baseline.*
- *Implemented GRPO with programmatic correctness/format rewards and on-policy DPO data generation; ran **N** ablations tracked in W&B.*
- *Implemented and pretrained a GPT-style transformer from scratch (attention, RoPE, training loop) on TinyStories.*
- *Deployed the model as a 4-bit GGUF (**~N MB**) with a public Gradio demo; quantization reduced size **K×** with **<M%** accuracy drop.*

> ⚠️ Only put numbers you actually measured. Interviewers will ask about them — and about what *didn't* work.

### Interview prep (be able to answer)
- Walk me through your pipeline. Why that order?
- Why mask prompt tokens in SFT?
- Derive / explain the DPO loss. What does β do?
- How is GRPO different from PPO? Why no critic?
- How did you prevent reward hacking? Give an example you saw.
- How did you know your improvements weren't noise or contamination?
- How much GPU memory does full fine-tuning a 0.5B model need, and why?

---

## 15. Cross-cutting Concerns

| Concern | Practice |
|---|---|
| **Reproducibility** | YAML config per run, seeds, pinned versions, git commit hash logged to W&B |
| **Experiment tracking** | Every run in W&B + a row in `EXPERIMENTS.md` (incl. failures) |
| **Testing** | Unit tests for data formatting, answer extraction, rewards |
| **Cost control** | Debug on tiny subsets on free GPUs; shut down rented GPUs; checkpoint often |
| **Secrets** | `.env` never committed; use HF/W&B tokens via env vars |
| **Licensing** | Record license of each model/dataset; your model card must respect them |
| **Data hygiene** | Decontaminate against every benchmark you report |
| **Honesty** | Report baselines, official-instruct reference, variance, and limitations |

### Standard per-run workflow
```
 write/modify config ──▶ 10-step debug run (tiny subset) ──▶ inspect batch & logs
        ▲                                                          │ ok?
        │                                                          ▼
  update EXPERIMENTS.md ◀── eval + read generations ◀── full run (W&B logged)
```

---

## 16. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Out-of-memory errors | LoRA/QLoRA, grad checkpointing, smaller batch + grad accum, shorter seq len |
| Free GPU sessions disconnect | Save checkpoints often, resume from checkpoint, push to Hub |
| Library version breakage | Pin versions; read the docs for *your* installed version |
| GRPO too slow on T4 | LoRA + G=4 + short completions; or rent a 24 GB GPU for a few hours |
| No improvement after DPO | Try on-policy pairs, tune β/LR; a null result is still a valid, documentable finding |
| Reward hacking | Strict parsing, unit tests, read rollouts every N steps |
| Benchmark contamination | n-gram decontamination step in Phase 2 |
| Scope creep / burnout | Phases 0–4 + 7 alone are a solid project; DPO/GRPO add depth. Ship incrementally. |

---

## 17. Stretch Goals

- Write your **own minimal DPO and GRPO loops** in plain PyTorch (no TRL) on the tiny model or 0.5B with LoRA — strongest possible signal of understanding.
- **Distillation:** generate reasoning traces from a larger open model and SFT on them; compare to GRPO.
- **Reward model:** train a small Bradley–Terry reward model and compare with DPO.
- Try a different domain with verifiable rewards (e.g. simple Python code with unit tests).
- Multi-GPU training with Accelerate/DeepSpeed ZeRO.
- Tool use: teach the model to call a calculator.

---

## 18. Final Deliverables Checklist

- [ ] GitHub repo with clean README, configs, tests, Makefile
- [ ] Tiny GPT from-scratch implementation + results
- [ ] 3 datasets on HF Hub with cards
- [ ] SFT, DPO, GRPO checkpoints on HF Hub with model cards
- [ ] Results table + charts (base → SFT → DPO → GRPO, + official instruct reference)
- [ ] Ablation results in `EXPERIMENTS.md`
- [ ] Quantized GGUF + benchmark table
- [ ] Live Gradio demo on HF Spaces
- [ ] W&B report
- [ ] Technical report `docs/REPORT.md`
- [ ] 5-part blog series + LinkedIn posts
- [ ] Learning log & paper notes
- [ ] Resume bullets with real numbers

---

**Next step:** Start **Phase 0** and, in parallel, the Week 1–2 items in [01_PREREQUISITES.md §18](01_PREREQUISITES.md#18-suggested-learning-timeline). When you're ready to build a phase, we can go through it together step by step — you write the code, and I'll explain, review, and help debug.
