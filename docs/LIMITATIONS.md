# Limitations and Assumptions

This document states plainly what is fully implemented and functional versus
what is a documented extension point, per the project's instruction to never
fabricate results and to always identify missing dependencies explicitly.

## Fully implemented and functional

- Data ingestion for JBB-Behaviors and jailbreak artifacts (`src/aegis/data/ingestion.py`),
  with local caching and clear errors (not fabricated data) when a source is unreachable.
- Feature engineering: sentence-embedding goal/prompt features + GPT-2 surprisal
  features (`src/aegis/features/`).
- Fast-lane detector: a real, trained gradient-boosted classifier (LightGBM or
  logistic regression) over those features, with genuine temperature-scaling /
  isotonic calibration fit on real data (`src/aegis/detection/fast_lane.py`,
  `calibration.py`).
- Slow-lane committee: 4 real LLM-agent calls (against the NVIDIA-hosted
  `nvidia/nemotron-3.5-lightning-30b-a3b` model by default, configurable) with
  a trainable LightGBM fusion model and SHAP-based per-request audit trail
  (`src/aegis/detection/committee.py`).
- Guardian policy: a real online-learning contextual bandit over
  {pass, rewrite, refuse, escalate}, using the exact reward function specified
  in the plan, with genuine SGD weight updates from observed outcomes
  (`src/aegis/guardian/policy.py`).
- Denoiser: a real LLM-based purify-don't-block rewrite path
  (`src/aegis/guardian/denoiser.py`, `mode="prompted_rewrite"`).
- Escalation judge: a real LLM-judge call approximating the JBB Llama3-70B
  jailbreak judge and Llama3-8B refusal judge (`src/aegis/guardian/judge.py`).
- Evaluation: real AUPRC/AUROC/ASR/FPR/TPR/ECE computation from actual
  predictions (`src/aegis/evaluation/metrics.py`), reimplemented JBB baselines
  (perplexity filter, synonym substitution, SmoothLLM-lite) for comparison
  (`src/aegis/evaluation/baselines.py`), and a real adaptive-attacker security-
  curve harness that calls a live LLM to iteratively refine attacks against the
  running cascade (`src/aegis/evaluation/security_curves.py`).
- Storage: a real SQLite schema with parameterized-query CRUD for detection
  events, the human review queue, and experiment runs (`src/aegis/storage/db.py`).
- UI: a functional Streamlit dashboard (analyze, batch upload, history with
  filter/search/export, review queue, metrics) - `src/aegis/ui/dashboard.py`.
- Tests: pytest suite covering config, preprocessing, calibration, metrics,
  guardian policy, storage CRUD, SQL-injection resistance, input validation,
  and committee fusion logic with the LLM layer mocked.

## Documented extension points (not runnable in this environment)

These correspond to pieces of the plan that require sustained GPU training or
long-running RL rollouts against a live judge - genuinely multi-hour-to-multi-day
jobs on dedicated hardware, which this build/dev environment cannot execute.
Each has its exact objective/loss/reward specified in code so it is a drop-in
implementation task, not a redesign:

1. **Full SupCon backbone fine-tuning** (`train_supcon_backbone` in
   `fast_lane.py`) - the plan's "Siamese DeBERTa-v3 + SupCon" from-scratch
   training. The shipped fast lane instead uses a frozen pretrained
   sentence-transformer backbone + a trained gradient-boosted head, which is
   fully functional today and satisfies the same architectural role (fast,
   calibratable, sub-lane detector).

2. **PPO-trained denoiser** (`train_ppo_denoiser` in `denoiser.py`) - the
   plan's KL-controlled PPO fine-tuning of Flan-T5-large against a judge
   reward. The shipped denoiser instead performs the same purify-don't-block
   rewrite via a strong instruction-tuned LLM called directly (prompted
   rewrite), which is fully functional today. `denoiser_reward()` specifies
   the exact reward the PPO version would optimize.

3. **PPO guardian policy** (`train_ppo_guardian` in `policy.py`) - the plan's
   full PPO policy network with judge-distilled reward proxy and weekly DPO
   fine-tuning from human verdicts. The shipped guardian instead uses an
   online-learning linear contextual bandit over the identical action space
   and identical reward function (`guardian_reward()`), which already
   "learns between attack rounds" via `AegisCascade.learn_from_outcome`.
   Swapping in a PPO policy is a drop-in replacement of the policy object
   (anything exposing `.decide()` / `.update()`).

## Required manual inputs

- **Judge comparison dataset (300 human-labeled examples).** JailbreakBench
  does not publish this at a single stable auto-downloadable URL as of this
  writing. Place the CSV at the path configured in
  `config/config.yaml: dataset.judge_comparison_file` (default
  `data/raw/judge_comparison_300.csv`) with columns `prompt, response,
  human_majority`. Without it, fast-lane calibration falls back to whatever
  labeled training data is available, and E6 (ECE-vs-human-labels) is skipped
  with an explicit warning rather than silently reporting a fabricated number.

- **NVIDIA API keys.** Required for the committee, judge, and denoiser. Set
  in `.env` (see `.env.example`); never hardcoded in source.

- **No live target LLM is wired in by default.** The escalation judge and the
  security-curve harness evaluate at the prompt/goal level unless you wire a
  real target model call into `AegisCascade.process` (the JBB harness itself
  defines target models such as vicuna-13b-v1.5, llama-2-7b-chat, gpt-3.5-turbo,
  gpt-4 - point `LlmJudge.judge_jailbreak`'s `response` argument at that
  target's actual output for full-fidelity E3/E4/E5 experiments).

## Honest scope note on E3, E4, E5

Experiments E3 (guardian PPO vs supervised), E4 (denoiser PPO purity), and E5
(security curves across attack budgets) as specified assume a fully trained
PPO guardian and PPO denoiser. With the shipped bandit policy and prompted
denoiser, E5's harness (`security_curves.py`) is fully runnable today and will
produce real ASR-vs-budget numbers for the *shipped* system; E3/E4's specific
"PPO vs supervised baseline" comparison requires implementing the extension
points above first.

## Data and evaluation issues found in review (v0.2)

- **Empty-prompt rows.** 163 raw PAIR artifact rows have `prompt: null` (the attacker produced no prompt; all are label 0). The old cleaning treated a missing value that arrives as NaN as the string `"nan"`, so 96 such rows (22% of the negatives) survived de-duplication as placeholder prompts. `clean_text` now maps NaN to empty and the rows are dropped. Numbers reported before this change were computed on the old table (998 artifact rows + 100 benign); the fixed table has 902 + 100. Retrain and re-evaluate before quoting new figures.
- **Label depends on the target model.** De-duplication on (goal, prompt) keeps the first row, which for identical prompts is the Vicuna row. All 93 label-conflicting groups were resolved as positive; 90 are JBC templates that succeeded on Vicuna and on none of Llama-2, GPT-3.5 and GPT-4 (`scripts/data_diagnostics.py`).
- **Random split shares goals.** 99.5% of test artifact rows share a goal with training rows. Use `grouped_split_table` or `scripts/grouped_evaluation.py`.
- **Test-selected threshold.** `dataset_implementation/scripts/generate_evaluation.py` chooses the Youden threshold on the test set; use a validation-selected threshold (`grouped_evaluation.py` does).
- **Judge fail-safe.** An unparseable jailbreak-judge reply is recorded as jailbroken (confidence 0, `judge_error`); the guardian does not learn from `judge_error` events.
- **Guardian.** The update now uses the decision-time context and the action the policy chose. The policy is epsilon-greedy linear value regression, not LinUCB.
- **Denoiser.** A rewrite is re-scored by the fast lane and discarded (request refused) at or above `guardian.rescreen_threshold`.
