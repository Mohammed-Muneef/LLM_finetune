# LLM_finetune

A 3-phase fine-tuning project demonstrating a **quantifiable** before/after improvement on a narrow task.

| Phase | Goal | Status |
|-------|------|--------|
| **1. SFT** | QLoRA fine-tune of Qwen2.5-3B for **structured JSON extraction** | ✅ Complete |
| 2. DPO | Preference tuning over Phase 1 baseline | ⬜ Planned |
| 3. Write-up | Training curves + before/after comparison | ⬜ Planned |

## Results (Phase 1)

Base vs. fine-tuned Qwen2.5-3B on the held-out eval set (100 examples, greedy decoding):

| Metric | Base | Fine-tuned | Δ |
|--------|------|-----------|------|
| **JSON validity rate** | 16% | **100%** | **+84** |
| **Exact match** (JSON-normalized) | 13% | **78%** | **+65** |

The base model rarely emits parseable JSON; after fine-tuning **every output parses** and 78% match the
reference exactly. Refusal precision/recall are `NaN` because `json_mode_singleturn` contains no refusal
cases (every prompt expects a JSON answer) — the metric is wired up but only becomes meaningful once
"unanswerable" examples are added to the eval set.

## Phase 1 — Supervised Fine-Tuning

**Model:** `Qwen/Qwen2.5-3B` (QLoRA, 4-bit) · **Data:** `json_mode_singleturn` subset of
`NousResearch/hermes-function-calling-v1` · **Framework:** [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) · **Tracking:** Weights & Biases.

Notebook: [Phase1_SFT_Kaggle.ipynb](Phase1_SFT_Kaggle.ipynb)

### Environment: Kaggle with 2× T4

T4 is a Turing GPU (sm_75) and does **not** support Flash Attention 2 or bf16; the Turing-safe attention
backends don't support sample packing. The notebook is configured accordingly: `attn_implementation: sdpa`,
`fp16`, `sample_packing: false`, and **single-GPU** training (4-bit Qwen2.5-3B ~2 GB fits one T4 with room to
spare; multi-GPU QLoRA is fragile).

> **Why 3B, not 7B?** Loading a 7B checkpoint (15 GB) OOM-kills the Kaggle host RAM during k-bit conversion,
> and the 2048-token backward pass is at the VRAM limit on a single 15 GB T4. Qwen2.5-3B runs comfortably end
> to end while still giving a clear before/after lift.

### Setup
1. **Settings → Accelerator → GPU T4 ×2**
2. **Settings → Internet → On**
3. **Add-ons → Secrets** → add `HF_TOKEN` (Write access) and `WANDB_API_KEY`

### Run order
1. `nvidia-smi` + install (the install guard asserts device capability `(7,5)`)
2. Auth (Kaggle Secrets) → data prep (writes `/kaggle/working/{train,eval}.jsonl`)
3. Write `axolotl_sft.yml`
4. **Smoke test** — 20 steps, single GPU; confirm loss drops, no OOM/FA2/bf16 errors
5. **Base baseline eval** — run *before* full training so the "before" numbers survive an interruption
6. **Full training** — watch W&B for train/eval-loss + LR curves; adapter saved to `/kaggle/working/qwen-3b-hermes-sft`
7. **Fine-tuned eval + comparison** — produces the before/after table, logs to W&B, writes
   `/kaggle/working/before_after_metrics.csv`

### Metrics
- **JSON validity rate** — fraction of outputs that parse as JSON (over JSON-expected examples)
- **Exact match** — JSON-normalized (parse → canonical dump → compare), string-equality fallback
- **Refusal correctness** — precision & recall of declining to emit JSON when the reference is non-JSON

All three are reported overall and per category, for the base and fine-tuned models.
