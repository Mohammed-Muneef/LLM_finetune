# LLM_finetune

A 3-phase fine-tuning project demonstrating a **quantifiable** before/after improvement on a narrow task.

| Phase | Goal | Status |
|-------|------|--------|
| **1. SFT** | LoRA/QLoRA fine-tune for **structured JSON extraction** | ✅ Implemented |
| 2. DPO | Preference tuning over Phase 1 baseline | ⬜ Planned |
| 3. Write-up | Training curves + before/after comparison | ⬜ Planned |

## Phase 1 — Supervised Fine-Tuning

**Model:** `Qwen/Qwen2.5-7B` (QLoRA, 4-bit) · **Data:** `json_mode` + `structured_extraction` subset of
`NousResearch/hermes-function-calling-v1` · **Framework:** [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) · **Tracking:** Weights & Biases.

Notebook: [Phase1_SFT_Kaggle.ipynb](Phase1_SFT_Kaggle.ipynb)

### Environment: Kaggle with 2× T4

T4 is a Turing GPU (sm_75) and does **not** support Flash Attention 2 or bf16; the Turing-safe attention
backends don't support sample packing. The notebook is configured accordingly: `sdp_attention`, `fp16`,
`sample_packing: false`, and **single-GPU** training (4-bit Qwen2.5-7B ~5 GB fits one T4; multi-GPU QLoRA is
fragile).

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
6. **Full training** — watch W&B for train/eval-loss + LR curves; adapter saved to `/kaggle/working/qwen-7b-hermes-sft`
7. **Fine-tuned eval + comparison** — produces the before/after table, logs to W&B, writes
   `/kaggle/working/before_after_metrics.csv`

### Metrics
- **JSON validity rate** — fraction of outputs that parse as JSON (over JSON-expected examples)
- **Exact match** — JSON-normalized (parse → canonical dump → compare), string-equality fallback
- **Refusal correctness** — precision & recall of declining to emit JSON when the reference is non-JSON

All three are reported overall and per category, for the base and fine-tuned models.
