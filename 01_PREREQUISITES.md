# 01 — Prerequisites & Learning Roadmap

> **Project:** *TinyReasoner* — Training and post-training a small language model end to end (Pretraining → SFT → DPO → GRPO → Evaluation → Deployment)
>
> **Who this is for:** A fresher who wants to understand **every piece** of a modern LLM training pipeline, not just run someone else's script.
>
> **How to use this file:** Go through it top to bottom. Each section has **What**, **Why it matters for this project**, **Must know**, **Resources**, and **Self-check questions**. If you can answer every self-check question in a section without looking, you're ready to move on. Track your progress with the checkboxes.

---

## Table of Contents

0. [The Big Picture: what you're actually building](#0-the-big-picture)
1. [Programming & Tooling Foundations](#1-programming--tooling-foundations)
2. [Math Foundations](#2-math-foundations)
3. [Machine Learning & Deep Learning Fundamentals](#3-machine-learning--deep-learning-fundamentals)
4. [PyTorch](#4-pytorch)
5. [NLP Basics & Tokenization](#5-nlp-basics--tokenization)
6. [The Transformer Architecture](#6-the-transformer-architecture)
7. [How LLMs Are Trained (Pretraining)](#7-how-llms-are-trained-pretraining)
8. [Post-Training: SFT](#8-post-training-supervised-fine-tuning-sft)
9. [Post-Training: Preference Optimization (RLHF, DPO)](#9-post-training-preference-optimization-rlhf--dpo)
10. [Post-Training: RL with Verifiable Rewards (GRPO)](#10-post-training-rl-with-verifiable-rewards-grpo)
11. [Parameter-Efficient Fine-Tuning (LoRA / QLoRA)](#11-parameter-efficient-fine-tuning-lora--qlora)
12. [GPU, Memory & Training Efficiency](#12-gpu-memory--training-efficiency)
13. [The Hugging Face Ecosystem & Libraries](#13-the-hugging-face-ecosystem--libraries)
14. [Evaluation of LLMs](#14-evaluation-of-llms)
15. [Inference, Quantization & Deployment](#15-inference-quantization--deployment)
16. [Experiment Tracking, Reproducibility & MLOps](#16-experiment-tracking-reproducibility--mlops)
17. [Hardware / Compute Options](#17-hardware--compute-options)
18. [Suggested Learning Timeline](#18-suggested-learning-timeline)
19. [Key Papers Reading List](#19-key-papers-reading-list)
20. [Glossary](#20-glossary)
21. [How to Document Your Learning](#21-how-to-document-your-learning)

---

## 0. The Big Picture

Before learning the pieces, understand the whole pipeline you're going to build:

```
 ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
 │ PRETRAINING  │──▶│     SFT      │──▶│     DPO      │──▶│    GRPO      │──▶│   DEPLOY     │
 │ (next-token  │   │ (learn to    │   │ (learn what  │   │ (learn to be │   │ (quantize,   │
 │  prediction) │   │  follow      │   │  humans      │   │  CORRECT via │   │  serve, demo)│
 │              │   │  instructions│   │  prefer)     │   │  rewards)    │   │              │
 └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
   "knows language"   "is an assistant"   "is a nicer        "reasons better"   "is usable"
                                           assistant"
                          ▲                     ▲                  ▲
                          └───────── EVALUATION at every stage ────┘
```

| Stage | What the model learns | Data looks like | Loss / Objective |
|---|---|---|---|
| Pretraining | Grammar, facts, patterns of language | Raw text | Next-token cross-entropy |
| SFT | Format of conversations, following instructions | (prompt, ideal response) pairs | Cross-entropy on **response tokens only** |
| DPO | Prefer good answers over bad ones | (prompt, chosen, rejected) triples | DPO loss (log-sigmoid of reward margin) |
| GRPO | Produce answers that get high reward (e.g. correct math) | Prompts + a reward function | Policy gradient with group-relative advantage |

**Key insight to internalize:** Pretraining gives *knowledge*. Post-training (SFT/DPO/RL) mostly shapes *behavior* — format, style, helpfulness, and reasoning reliability. A small model won't become GPT-level, but you can show **measurable improvement** at each stage, which is exactly what makes this a strong resume project.

---

## 1. Programming & Tooling Foundations

### 1.1 Python (intermediate level)
- [ ] Functions, classes, dataclasses, type hints
- [ ] List/dict comprehensions, generators, iterators (`yield`) — datasets are streamed with these
- [ ] Decorators & context managers (`with torch.no_grad():`)
- [ ] Virtual environments (`venv`, `conda`, or `uv`)
- [ ] Packaging basics: `requirements.txt` / `pyproject.toml`
- [ ] Reading & writing JSON / JSONL (most LLM datasets are JSONL)
- [ ] `argparse` or YAML configs for scripts
- [ ] Logging (`logging` module) instead of `print`

**Self-check:** Can you write a generator that reads a 10 GB JSONL file line by line without loading it into memory?

### 1.2 Linux & Command Line
You'll be running jobs on cloud GPUs which are almost always Linux.
- [ ] Navigation, file ops, `grep`, `find`, `du -sh`, `df -h`
- [ ] `ssh`, `scp`/`rsync` to move files to/from a GPU machine
- [ ] `tmux` or `screen` — so training continues when your SSH disconnects (**critical**)
- [ ] `nvidia-smi` — check GPU usage & memory
- [ ] Environment variables (`export HF_TOKEN=...`, `CUDA_VISIBLE_DEVICES`)
- [ ] `htop`, `watch`

### 1.3 Git & GitHub
- [ ] commit, branch, merge, `.gitignore` (never commit model weights or API keys!)
- [ ] Writing a good README
- [ ] Git LFS basics (or just use the Hugging Face Hub for weights)

### 1.4 Jupyter / Colab / Kaggle Notebooks
- [ ] Good for exploration; **real training should be scripts** (`.py`) — learn why (reproducibility, long runs, version control).

**Resources:**
- *The Missing Semester of Your CS Education* (MIT) — shell, git, tmux, debugging
- Real Python tutorials for intermediate Python

---

## 2. Math Foundations

You do **not** need to be a mathematician. You need enough to **read the loss functions in papers and know what they're doing**.

### 2.1 Linear Algebra
- [ ] Vectors, matrices, matrix multiplication (shape rules: `(m×n)·(n×p) = (m×p)`)
- [ ] Dot product as similarity (this *is* attention)
- [ ] Transpose, batch matrix multiply
- [ ] Low-rank matrices: a `d×d` matrix approximated by `(d×r)·(r×d)` with `r ≪ d` → **this is LoRA**

### 2.2 Calculus
- [ ] Derivatives, partial derivatives, gradients
- [ ] Chain rule → **backpropagation is just the chain rule**
- [ ] Gradient descent: `θ ← θ − η·∇L(θ)`

### 2.3 Probability & Statistics
- [ ] Probability distributions; a language model outputs a **distribution over the vocabulary**
- [ ] Conditional probability: `P(next token | previous tokens)`
- [ ] Chain rule of probability: `P(x₁…xₙ) = Π P(xᵢ | x<ᵢ)`
- [ ] Log probabilities (why we use `log`: products become sums, numerical stability)
- [ ] Sampling: greedy, temperature, top-k, top-p
- [ ] Expectation, variance, mean/std normalization (used in GRPO advantages)
- [ ] Confidence intervals / standard error — to know if "62% vs 60%" is a real improvement

### 2.4 Information Theory (small but important)
- [ ] **Entropy** — uncertainty of a distribution
- [ ] **Cross-entropy** — the loss function for LMs
- [ ] **Perplexity** = `exp(cross-entropy)` — "how confused is the model"
- [ ] **KL divergence** — "how different are two distributions". Used in DPO/GRPO/PPO to keep the model from drifting too far from the reference model.

### 2.5 Softmax & Sigmoid
- [ ] `softmax(z)ᵢ = e^{zᵢ} / Σⱼ e^{zⱼ}` → turns logits into probabilities
- [ ] `σ(x) = 1/(1+e^{−x})` → appears in the DPO loss and Bradley–Terry model

**Self-check questions:**
1. If a model assigns probability 0.25 to the correct next token, what's the cross-entropy loss for that token? (Answer: `−ln(0.25) ≈ 1.386`)
2. Why is KL divergence not symmetric, and does it matter which direction we use?
3. A 4096×4096 weight matrix has ~16.7M params. A rank-8 LoRA adapter for it has how many? (Answer: `4096·8 + 8·4096 = 65,536`)

**Resources:**
- 3Blue1Brown — *Essence of Linear Algebra* and *Neural Networks* series (YouTube)
- *Mathematics for Machine Learning* (Deisenroth et al., free PDF) — use as reference, not cover-to-cover
- StatQuest (YouTube) for probability/statistics intuition

---

## 3. Machine Learning & Deep Learning Fundamentals

- [ ] Supervised learning: inputs, labels, loss, optimization
- [ ] Train / validation / test splits — and **why test data must never leak into training**
- [ ] Overfitting vs underfitting; reading loss curves
- [ ] Neural network = layers of `linear → nonlinearity`
- [ ] Activation functions: ReLU, GELU, SiLU/SwiGLU
- [ ] Backpropagation (conceptually + ideally once by hand)
- [ ] Optimizers: SGD → Momentum → **Adam / AdamW** (what weight decay does)
- [ ] Learning rate, **warmup**, **cosine decay** schedules
- [ ] Batch size, epochs, steps; **gradient accumulation**
- [ ] Normalization: BatchNorm vs **LayerNorm / RMSNorm** (LLMs use the latter)
- [ ] Regularization: dropout, weight decay
- [ ] Gradient clipping (why loss spikes happen and how clipping helps)
- [ ] Embeddings: turning discrete IDs into vectors

**Self-check:**
1. Your training loss goes down but validation loss goes up after epoch 2. What's happening and what do you do?
2. Why do we use learning-rate warmup for transformers?
3. What is the effective batch size if `per_device_batch=4`, `grad_accum=8`, `num_gpus=2`? (Answer: 64)

**Resources:**
- **Andrej Karpathy — *Neural Networks: Zero to Hero*** (YouTube). ⭐ The single best resource for this project. Do **all** of it, especially *micrograd*, *makemore*, and *Let's build GPT*.
- fast.ai *Practical Deep Learning for Coders*
- *Dive into Deep Learning* (d2l.ai, free)

---

## 4. PyTorch

You must be comfortable here, because every library you use (Transformers, TRL, PEFT) is PyTorch underneath, and debugging requires reading it.

- [ ] Tensors: creation, shapes, `view`/`reshape`, `permute`, broadcasting
- [ ] dtypes: `float32`, `float16`, `bfloat16`, `int8` — and what each costs in memory
- [ ] Devices: `.to("cuda")`, CPU ↔ GPU transfers
- [ ] Autograd: `requires_grad`, `.backward()`, `.grad`, `torch.no_grad()`
- [ ] `nn.Module`, `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`
- [ ] Writing a training loop by hand: forward → loss → backward → `optimizer.step()` → `zero_grad()`
- [ ] `Dataset` and `DataLoader`, custom `collate_fn` (padding!)
- [ ] `torch.nn.functional.cross_entropy` with `ignore_index=-100` (**this is how SFT masks prompt tokens**)
- [ ] Saving/loading `state_dict`, checkpoints
- [ ] Mixed precision: `torch.autocast`, `GradScaler` (fp16)
- [ ] `torch.compile` (nice to know)

**Self-check:** Write, from scratch, a training loop that trains a 2-layer MLP on MNIST on GPU. If you can't do this without looking things up every line, practice more before Phase 1.

**Resources:**
- Official PyTorch "Learn the Basics" tutorials
- Karpathy's *Let's build GPT* (uses pure PyTorch)

---

## 5. NLP Basics & Tokenization

- [ ] Why we can't feed raw strings to a model
- [ ] Character vs word vs **subword** tokenization
- [ ] **Byte-Pair Encoding (BPE)** — how it's trained (merge most-frequent pairs)
- [ ] Vocabulary size trade-offs
- [ ] Special tokens: `<bos>`, `<eos>`, `<pad>`, and chat tokens like `<|im_start|>`
- [ ] **Chat templates** — how a list of `{"role": ..., "content": ...}` messages becomes one string. Getting this wrong is the #1 silent bug in SFT.
- [ ] Padding side (left vs right) and attention masks
- [ ] Why "strawberry has how many r's" is hard for LLMs (tokenization!)

**Self-check:**
1. Using a Hugging Face tokenizer, print `tokenizer.apply_chat_template(messages, tokenize=False)` for a 2-turn conversation. Can you explain every special token?
2. Why should generation use **left** padding for batched inference?

**Resources:**
- Karpathy — *Let's build the GPT Tokenizer* (YouTube) + `minbpe` repo
- Hugging Face LLM Course — Tokenizers chapter
- Hugging Face docs — "Chat Templates"

---

## 6. The Transformer Architecture

This is the heart. Know it well enough to draw it from memory and implement a small one.

- [ ] Token embeddings + **positional information** (learned, sinusoidal, **RoPE**)
- [ ] **Self-attention**: Q, K, V; `softmax(QKᵀ/√d)·V`
- [ ] **Causal masking** — tokens can't look at the future
- [ ] **Multi-head attention**, and variants: **GQA** (grouped-query attention) / MQA
- [ ] Feed-forward / MLP block (SwiGLU in modern models)
- [ ] Residual connections & pre-norm (RMSNorm)
- [ ] The LM head: hidden state → logits over vocabulary; weight tying
- [ ] **KV cache** — why inference is fast after the first token
- [ ] Decoder-only (GPT/Llama/Qwen) vs encoder-only (BERT) vs encoder-decoder (T5)
- [ ] Parameter counting: where are the parameters? (embeddings, attention, MLP)

```
 Input tokens ─▶ Embedding ─▶ ┌───────────────────────────────┐ × N layers ─▶ RMSNorm ─▶ LM Head ─▶ logits
                              │ x = x + Attn(RMSNorm(x))      │
                              │ x = x + MLP(RMSNorm(x))       │
                              └───────────────────────────────┘
```

**Self-check:**
1. Why divide by `√d_k` in attention?
2. What's the memory/compute complexity of attention w.r.t. sequence length?
3. What does a KV cache store, and why does it grow with sequence length?
4. Open `config.json` of a small model (e.g. Qwen2.5-0.5B or SmolLM2-360M) on Hugging Face. Explain each field (`hidden_size`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `rope_theta`, `tie_word_embeddings`...).

**Resources:**
- *Attention Is All You Need* (Vaswani et al., 2017)
- Jay Alammar — *The Illustrated Transformer* / *The Illustrated GPT-2*
- Karpathy — *Let's build GPT: from scratch, in code, spelled out* + `nanoGPT` repo
- Sebastian Raschka — *Build a Large Language Model (From Scratch)* (book + GitHub code) ⭐
- 3Blue1Brown — Transformers / Attention videos

---

## 7. How LLMs Are Trained (Pretraining)

- [ ] Objective: next-token prediction with cross-entropy
- [ ] Data: web text, filtering, deduplication (know what FineWeb is)
- [ ] Packing sequences to a fixed context length
- [ ] **Scaling laws** (Kaplan, Chinchilla): roughly ~20 tokens per parameter as a compute-optimal rule of thumb
- [ ] Base model vs Instruct model — **you will start post-training from a *base* model**
- [ ] Why we won't pretrain a useful model ourselves (cost), but **will** pretrain a tiny one to learn

**Self-check:** By the Chinchilla rule of thumb, how many tokens would a compute-optimal 500M-param model want? (~10B tokens). Why do modern small models train on far more than that?

---

## 8. Post-Training: Supervised Fine-Tuning (SFT)

- [ ] What SFT is: continue training on curated (instruction → response) examples
- [ ] **Loss masking**: compute loss only on assistant tokens, not on the user prompt (`labels = -100` for prompt tokens)
- [ ] Chat templates & conversation formatting
- [ ] Data quality > quantity (*LIMA: Less Is More for Alignment*)
- [ ] Dataset mixtures: general chat + domain (math, code)
- [ ] Packing vs padding
- [ ] Typical hyperparameters (LR much smaller than pretraining, e.g. 1e-5 to 2e-5 full FT, ~1e-4 to 2e-4 for LoRA; 1–3 epochs)
- [ ] Failure modes: overfitting, catastrophic forgetting, repetition loops, model never stops (missing EOS!)

**Self-check:**
1. Why mask the prompt tokens? What happens if you don't?
2. Your SFT model keeps generating forever. What's the most likely cause?

**Resources:**
- *Training language models to follow instructions with human feedback* (InstructGPT, Ouyang et al., 2022)
- *LIMA* (Zhou et al., 2023)
- *Tülu 3* technical report (AI2) — excellent, fully open post-training recipe ⭐
- Hugging Face TRL docs — `SFTTrainer`
- Hugging Face *SmolLM* / *smol-course* (free, hands-on post-training course for small models) ⭐

---

## 9. Post-Training: Preference Optimization (RLHF & DPO)

### 9.1 Classical RLHF (understand conceptually)
- [ ] Collect human preference pairs (A better than B)
- [ ] Train a **reward model** (Bradley–Terry: `P(A ≻ B) = σ(r(A) − r(B))`)
- [ ] Optimize the policy with **PPO** against the reward model + **KL penalty** to a reference model
- [ ] Why it's hard: 4 models in memory (policy, reference, reward, value), unstable, expensive

### 9.2 DPO — Direct Preference Optimization (you'll implement/run this)
- [ ] Key idea: skip the explicit reward model; optimize preferences directly
- [ ] The loss:

  ```
  L_DPO = −log σ( β · [ (log πθ(y_w|x) − log π_ref(y_w|x)) − (log πθ(y_l|x) − log π_ref(y_l|x)) ] )
  ```
  - `y_w` = chosen (winner), `y_l` = rejected (loser), `π_ref` = frozen SFT model, `β` = strength of staying close to reference
- [ ] What "implicit reward" means: `β · log(πθ/π_ref)`
- [ ] Metrics to watch: `rewards/chosen`, `rewards/rejected`, `rewards/margins`, `rewards/accuracies`
- [ ] Variants to know by name: IPO, KTO, ORPO, SimPO
- [ ] On-policy vs off-policy preference data

**Self-check:**
1. What does `β` control? What happens if it's very small?
2. Why do we need a reference model in DPO?
3. In training logs, chosen rewards and rejected rewards are *both* going down. Is that a problem?

**Resources:**
- *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (Rafailov et al., 2023) ⭐
- Nathan Lambert — *RLHF Book* (free online, rlhfbook.com) ⭐
- Hugging Face blog posts on RLHF and DPO; TRL `DPOTrainer` docs

---

## 10. Post-Training: RL with Verifiable Rewards (GRPO)

This is the technique behind recent "reasoning" models and the most impressive part of your project.

- [ ] RL vocabulary: **policy**, **action** (token), **trajectory/rollout** (full completion), **reward**, **advantage**
- [ ] Policy gradient intuition: increase probability of actions that led to above-average reward
- [ ] **Verifiable rewards (RLVR):** instead of a learned reward model, use a program — e.g. "is the final number equal to the ground-truth answer?" (+1/0), "did it use the required `<answer>` format?"
- [ ] **GRPO (Group Relative Policy Optimization):**
  1. For each prompt, sample a **group** of `G` completions
  2. Score each with the reward function
  3. Advantage = `(reward − mean(group)) / std(group)` → no value/critic model needed
  4. Update policy with a clipped (PPO-style) objective + optional KL to reference
- [ ] Why GRPO is cheaper than PPO (no critic model)
- [ ] **Reward hacking** — model finds loopholes in your reward function (e.g., prints many numbers hoping one matches)
- [ ] Why generation speed dominates RL training time (→ vLLM for rollouts)
- [ ] Important practical knobs: group size, max completion length, temperature, learning rate, KL β

**Self-check:**
1. If all 8 completions in a group get reward 1, what is the advantage for each? What does the model learn from that prompt? (Answer: 0 → nothing. That's why prompt difficulty matters.)
2. Give two ways a model could "hack" a math-correctness reward, and how you'd guard against them.

**Resources:**
- *DeepSeekMath* paper (Shao et al., 2024) — introduces GRPO ⭐
- *DeepSeek-R1* paper (2025) — RL for reasoning at scale
- Tülu 3 report — RLVR section
- TRL `GRPOTrainer` docs
- OpenAI *Spinning Up in Deep RL* — for RL fundamentals (policy gradient, PPO)

---

## 11. Parameter-Efficient Fine-Tuning (LoRA / QLoRA)

- [ ] **Full fine-tuning** — update all weights (best quality, most memory)
- [ ] **LoRA:** freeze `W`, learn `ΔW = B·A` where `A: r×d`, `B: d×r`. Only train `A`, `B`.
  - Hyperparameters: `r` (rank), `lora_alpha` (scaling), `target_modules` (which layers), `lora_dropout`
- [ ] **QLoRA:** load the frozen base in **4-bit (NF4)**, train LoRA adapters in bf16/fp16 → fine-tune bigger models on small GPUs
- [ ] Merging adapters back into the base model (`merge_and_unload`)
- [ ] When LoRA is "good enough" and when it isn't

**Self-check:** Why is `B` initialized to zeros in LoRA? (So that training starts from exactly the base model.)

**Resources:**
- *LoRA* paper (Hu et al., 2021), *QLoRA* paper (Dettmers et al., 2023)
- Hugging Face PEFT docs
- Sebastian Raschka's articles on LoRA practical tips

---

## 12. GPU, Memory & Training Efficiency

This is what separates "ran a notebook" from "understands training". Interviewers love these questions.

### 12.1 Memory math (memorize this)
For **full fine-tuning** with AdamW in mixed precision, roughly **~16 bytes per parameter** before activations:

| Item | Bytes / param |
|---|---|
| Model weights (bf16) | 2 |
| Gradients (bf16) | 2 |
| fp32 master weights | 4 |
| Adam 1st moment (fp32) | 4 |
| Adam 2nd moment (fp32) | 4 |
| **Total** | **~16** |

→ 0.5B params ≈ **8 GB** + activations. 1.5B ≈ 24 GB + activations.
For **inference** in bf16: ~2 bytes/param (+ KV cache). In 4-bit: ~0.5 bytes/param.

### 12.2 Techniques
- [ ] **Mixed precision:** fp16 vs **bf16** (bf16 has fp32's range → no loss scaling needed). ⚠️ T4 GPUs (Colab/Kaggle free tier) **do not support bf16** efficiently → use fp16.
- [ ] **Gradient accumulation** — simulate big batches on small GPUs
- [ ] **Gradient checkpointing** — trade compute for memory (recompute activations in backward)
- [ ] **FlashAttention / SDPA** — memory-efficient attention
- [ ] **8-bit optimizers** (bitsandbytes) — shrink optimizer state
- [ ] Sequence length is a big memory driver; truncate sensibly
- [ ] Multi-GPU basics (nice to know): DDP, FSDP, DeepSpeed ZeRO stages 1/2/3

**Self-check:**
1. You get `CUDA out of memory`. List 5 things you can try, in order. (Smaller batch + more grad accum, gradient checkpointing, shorter max length, LoRA/QLoRA, 8-bit optimizer, smaller model.)
2. Why might training be slow even though GPU memory is full? (Check GPU **utilization** in `nvidia-smi` — maybe data loading or CPU bottleneck.)

**Resources:**
- Hugging Face docs — "Methods and tools for efficient training on a single GPU" ⭐
- Hugging Face *Ultra-Scale Playbook* (for multi-GPU concepts)
- EleutherAI blog — *Transformer Math 101* ⭐

---

## 13. The Hugging Face Ecosystem & Libraries

| Library | What you use it for |
|---|---|
| `transformers` | Load models/tokenizers (`AutoModelForCausalLM`, `AutoTokenizer`), `generate()` |
| `datasets` | Load, map, filter, split, stream datasets; push to Hub |
| `trl` | `SFTTrainer`, `DPOTrainer`, `GRPOTrainer` ⭐ |
| `peft` | LoRA / QLoRA adapters |
| `accelerate` | Device placement, mixed precision, multi-GPU launch |
| `bitsandbytes` | 4-bit/8-bit quantization, 8-bit optimizers |
| `huggingface_hub` | Upload models, datasets, write model cards |
| `lm-evaluation-harness` (EleutherAI) | Standard benchmarks |
| `vllm` | Fast inference & GRPO rollouts |
| `wandb` (Weights & Biases) | Experiment tracking & charts |
| `gradio` | Quick web demo (host on HF Spaces) |
| `llama.cpp` / GGUF | Run quantized models on CPU/laptop |

- [ ] Create a Hugging Face account + access token
- [ ] Understand Hub repos: model repos, dataset repos, Spaces
- [ ] Read the source of `SFTTrainer` once — you'll understand far more than from docs alone
- [ ] ⚠️ These libraries change fast. **Pin versions** in `requirements.txt` and always check the docs for the version you installed.

---

## 14. Evaluation of LLMs

- [ ] Why loss alone isn't enough
- [ ] **Benchmark types:**
  - Knowledge/multiple-choice: MMLU, ARC, HellaSwag (log-likelihood based)
  - Math reasoning: **GSM8K**, MATH (generate → extract answer → exact match)
  - Instruction following: **IFEval** (verifiable format constraints)
  - Chat quality: AlpacaEval / MT-Bench style **LLM-as-a-judge** (win rate vs a baseline)
- [ ] **Zero-shot vs few-shot**, prompt format sensitivity
- [ ] **Answer extraction** — regex parsing of final answers; a bad parser = fake results
- [ ] **pass@1** vs **pass@k**, maj@k (majority voting)
- [ ] **Data contamination** — make sure test questions aren't in your training data
- [ ] **Variance:** different seeds/temperatures change scores; report greedy decoding or average multiple runs
- [ ] Qualitative eval: keep a fixed set of ~20 "vibe check" prompts and compare outputs across stages
- [ ] Regression checks: did DPO/GRPO make general abilities worse? ("alignment tax")

**Resources:**
- EleutherAI `lm-evaluation-harness` README
- Hugging Face *Evaluation Guidebook* (GitHub, by Clémentine Fourrier) ⭐

---

## 15. Inference, Quantization & Deployment

- [ ] Decoding: greedy, sampling, temperature, top-p, repetition penalty, max_new_tokens, stop tokens
- [ ] KV cache, batching, why **vLLM** is fast (PagedAttention, continuous batching)
- [ ] **Quantization:** post-training quantization (GPTQ, AWQ), bitsandbytes, **GGUF** (llama.cpp / Ollama)
- [ ] Measuring quality loss after quantization (re-run your eval!)
- [ ] Serving: an OpenAI-compatible API (vLLM serve), FastAPI wrapper
- [ ] Demo: **Gradio** app on **Hugging Face Spaces**
- [ ] Model cards: intended use, training data, limitations, evaluation results, license

---

## 16. Experiment Tracking, Reproducibility & MLOps

- [ ] **Weights & Biases** (or MLflow / TensorBoard): log loss, LR, grad norm, eval metrics, sample generations
- [ ] Config files (YAML) for every run — no hardcoded hyperparameters
- [ ] Set seeds (`transformers.set_seed`)
- [ ] Naming convention for runs: `sft_qwen0.5b_lr2e-5_ep2_2026-12-10`
- [ ] Checkpointing & resuming training
- [ ] Separate code (GitHub) from artifacts (HF Hub / W&B)
- [ ] A results table that you update after every experiment (even failed ones — **document failures, they're the best learning content**)
- [ ] Nice to have: `Makefile`, `pytest` for data-processing functions, `ruff`/`black` for formatting

---

## 17. Hardware / Compute Options

| Option | GPU | Good for | Notes |
|---|---|---|---|
| Google Colab (free) | T4 16 GB | Learning, tiny pretraining, QLoRA SFT | Session limits, no bf16, disconnects |
| Kaggle Notebooks (free) | T4 ×2 / P100 | SFT, DPO on ≤0.5B, evals | Weekly GPU-hour quota |
| Colab Pro / paid | L4 / A100 | Faster everything | Compute units |
| Rented cloud GPU (RunPod, Lambda, Vast.ai, etc.) | RTX 4090 / A10 / A100 / H100 | GRPO, full fine-tuning | Pay per hour; **always shut down when idle** |
| Your laptop (CPU / small GPU) | — | Code dev, data prep, GGUF inference | Develop locally, train remotely |

**Budget tip:** Do all debugging on tiny subsets (100 examples, 10 steps) on free GPUs. Only rent a bigger GPU when the pipeline runs end-to-end without errors. A careful fresher can finish this whole project for roughly the cost of a few dinners out (check current prices, they change).

---

## 18. Suggested Learning Timeline

Assuming ~2–3 hours/day. Adjust freely. Learning and building **overlap** — you don't need to finish everything before starting Phase 0.

| Week | Learn | Build alongside |
|---|---|---|
| 1 | Python refresh, Linux, Git, PyTorch basics | Repo setup, MNIST loop in PyTorch |
| 2 | Karpathy *micrograd* + *makemore*; math refresh (gradients, cross-entropy, softmax) | Bigram/MLP char model |
| 3 | Transformer architecture; Karpathy *Let's build GPT*; tokenization | **Phase 1:** tiny GPT pretraining |
| 4 | HF Transformers/Datasets; chat templates; SFT theory; LoRA | **Phase 2:** data pipeline |
| 5 | TRL SFTTrainer; GPU memory math; W&B | **Phase 3:** SFT runs |
| 6 | Evaluation methods; lm-eval-harness | **Phase 4:** eval harness + baselines |
| 7 | RLHF concepts, DPO paper | **Phase 5:** DPO |
| 8 | RL basics, policy gradient, GRPO paper | **Phase 6:** GRPO |
| 9 | Quantization, vLLM, Gradio | **Phase 7:** deploy & demo |
| 10 | — | **Phase 8:** final report, blog, resume, polish |

---

## 19. Key Papers Reading List

Read in this order. For each, write a ½-page summary in your learning log (see §21).

| # | Paper | Why |
|---|---|---|
| 1 | Attention Is All You Need (2017) | The Transformer |
| 2 | Language Models are Unsupervised Multitask Learners (GPT-2, 2019) | Decoder-only LMs |
| 3 | Training Compute-Optimal LLMs (Chinchilla, 2022) | Scaling laws |
| 4 | Training LMs to follow instructions with human feedback (InstructGPT, 2022) | SFT + RLHF pipeline |
| 5 | LIMA: Less Is More for Alignment (2023) | Data quality in SFT |
| 6 | LoRA (2021) & QLoRA (2023) | Efficient fine-tuning |
| 7 | Direct Preference Optimization (2023) | DPO |
| 8 | DeepSeekMath (2024) | GRPO |
| 9 | Tülu 3: Pushing Frontiers in Open LM Post-Training (2024) | Full open recipe incl. RLVR |
| 10 | DeepSeek-R1 (2025) | RL for reasoning |
| 11 | SmolLM2 report (2025) | Small model data-centric training |

Tip: use the "three-pass" approach — (1) abstract + figures + conclusion, (2) method section, (3) only if implementing, the details/appendix.

---

## 20. Glossary

| Term | Meaning |
|---|---|
| Logits | Raw, unnormalized scores before softmax |
| Token | A unit of text after tokenization (often a sub-word) |
| Context length | Max number of tokens the model sees at once |
| Base model | Pretrained only; continues text, doesn't "chat" |
| Instruct/Chat model | Base model + post-training |
| Policy | In RL terms, the model being trained |
| Reference model | Frozen copy (usually the SFT model) used for KL regularization |
| Reward model | A model that scores responses |
| Advantage | How much better an action/response was vs. expected |
| KL penalty | Keeps the trained model close to the reference |
| Rollout | Generating completions from the current policy (RL) |
| Reward hacking | Exploiting flaws in the reward function |
| Alignment tax | Loss of general capability caused by alignment training |
| Catastrophic forgetting | Forgetting earlier knowledge after fine-tuning |
| Contamination | Test data present in training data |
| Adapter | Small trainable module (e.g. LoRA) attached to a frozen model |
| Gradient checkpointing | Saving memory by recomputing activations |
| Packing | Concatenating multiple short examples into one sequence |
| GGUF | File format for quantized models used by llama.cpp/Ollama |

---

## 21. How to Document Your Learning

Since you want to share your learning, set this up **from Day 1**:

```
docs/
├── learning-log/
│   ├── 2026-12-08-tokenization.md
│   ├── 2026-12-10-why-mask-prompt-tokens.md
│   └── ...
├── paper-notes/
│   ├── 01-attention-is-all-you-need.md
│   └── ...
├── experiments/
│   └── EXPERIMENTS.md        # running table of every run + result + conclusion
└── blog/
    ├── part-1-pretraining-a-tiny-gpt.md
    ├── part-2-sft.md
    └── ...
```

**Learning-log entry template:**

```markdown
# <Date> — <Topic>

## What I was trying to do
## What I learned (in my own words)
## Code / diagram / equation that made it click
## What confused me / what went wrong
## How I fixed it
## Open questions
```

**Experiment entry template (in EXPERIMENTS.md):**

| Run ID | Phase | Model | Key hyperparams | Data | Metric(s) | Result | Conclusion |
|---|---|---|---|---|---|---|---|
| sft-003 | SFT | Qwen2.5-0.5B | LR 2e-5, 2 ep, LoRA r=16 | mix-v2 (20k) | GSM8K / IFEval | 31.2 / 40.1 | LR too high → forgetting; try 1e-5 |

**Sharing ideas:** a blog series (Medium / Hashnode / personal site / HF blog community posts), LinkedIn posts per phase with a chart, a clean GitHub README with a results table, and a public Hugging Face model + Gradio Space.

---

### ✅ Readiness checklist before starting Phase 1

- [ ] I can write a PyTorch training loop from scratch
- [ ] I can explain self-attention and draw a transformer block
- [ ] I can explain cross-entropy, softmax, and KL divergence
- [ ] I have watched Karpathy's *Let's build GPT*
- [ ] I have a GitHub repo, HF account, W&B account, and GPU access (Colab/Kaggle)

You don't need to know DPO/GRPO before starting — you'll learn those right before their phases.

➡️ Next: read **[02_ARCHITECTURE.md](02_ARCHITECTURE.md)**.
