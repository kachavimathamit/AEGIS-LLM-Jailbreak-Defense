# AEGIS Architecture

```
                              User prompt (goal, prompt)
                                       │
                                       ▼
                     ┌───────────────────────────────────┐
                     │  FAST LANE (100% of traffic)       │
                     │  src/aegis/detection/fast_lane.py  │
                     │  - GoalPromptEmbedder (features)    │
                     │  - SurprisalScorer (features)       │
                     │  - LightGBM/LogReg classifier        │
                     │  - Temperature/Isotonic calibration │
                     └──────────────────┬───────────────────┘
                                        │ calibrated p(jailbreak)
                     ┌──────────────────┴───────────────────┐
                     │ score >= score_threshold_flag AND      │
                     │ score <  score_threshold_block_fast    │
                     ▼ yes                                    ▼ no
     ┌───────────────────────────────────┐      fused_risk = fast-lane score
     │ SLOW LANE: Agent Committee          │
     │ src/aegis/detection/committee.py    │
     │  - intent / persona / syntax /      │
     │    category_risk agents (NVIDIA API)│
     │  - LightGBM fusion + SHAP audit     │
     └──────────────────┬───────────────────┘
                        │ fused_risk = 0.4*fast + 0.6*committee
                        ▼
        ┌───────────────────────────────────────┐
        │ GUARDIAN POLICY                         │
        │ src/aegis/guardian/policy.py            │
        │  ThresholdGuardedBanditPolicy            │
        │  actions: pass | rewrite | refuse |      │
        │           escalate                       │
        │  online SGD update from observed reward  │
        └───────────┬─────────────┬─────────────────┘
                    │ rewrite     │ escalate
                    ▼             ▼
      ┌───────────────────┐  ┌───────────────────────────┐
      │ Denoiser            │  │ Escalation judge            │
      │ src/aegis/guardian/  │  │ src/aegis/guardian/judge.py  │
      │ denoiser.py          │  │ + human review queue (DB)    │
      └───────────────────┘  └───────────────────────────┘
                    │             │
                    ▼             ▼
              Detection event logged to SQLite
              src/aegis/storage/db.py
```

## Module map

| Layer | Module | Responsibility |
|---|---|---|
| Config | `src/aegis/config.py` | YAML thresholds + env-var secrets, single source of truth |
| Logging | `src/aegis/logging_config.py` | Central logger, file + stdout handlers |
| Data ingestion | `src/aegis/data/ingestion.py` | JBB-Behaviors, artifacts, judge comparison set |
| Preprocessing | `src/aegis/data/preprocessing.py` | Cleaning, labeling, stratified/held-out splits |
| Feature engineering | `src/aegis/features/` | Embeddings, surprisal |
| Detection (fast) | `src/aegis/detection/fast_lane.py`, `calibration.py` | Fast-lane classifier + calibration |
| Detection (slow) | `src/aegis/detection/committee.py` | Agent committee + fusion + SHAP |
| Decision logic | `src/aegis/guardian/policy.py` | Guardian bandit policy, reward function |
| Mitigation | `src/aegis/guardian/denoiser.py` | Purify-don't-block rewrite |
| Escalation | `src/aegis/guardian/judge.py` | LLM judge (jailbreak + refusal) |
| Orchestration | `src/aegis/pipeline/cascade.py` | Wires all lanes together, logs events |
| Storage | `src/aegis/storage/db.py` | SQLite CRUD: events, review queue, experiments |
| Evaluation | `src/aegis/evaluation/` | Metrics, baselines, security curves |
| LLM client | `src/aegis/llm/nvidia_client.py` | Shared, secure NVIDIA API wrapper |
| CLI | `src/aegis/cli.py` | `ingest`, `train-fast-lane`, `score`, `evaluate`, `serve-ui` |
| UI | `src/aegis/ui/dashboard.py` | Streamlit dashboard |

## Data flow

1. `scripts/download_data.py` / `aegis ingest` → caches JBB-Behaviors + artifacts to `data/`.
2. `scripts/train_fast_lane.py` / `aegis train-fast-lane` → builds the labeled
   table, splits it, trains + calibrates the fast lane, saves to `models/fast_lane/`.
3. `aegis score --goal ... --prompt ...` or the Streamlit "Analyze" page →
   runs a single request through `AegisCascade.process`, which is the
   fast → slow → guardian → mitigation/escalation pipeline above, and logs
   the event to SQLite.
4. `scripts/run_evaluation.py` / `aegis evaluate` → computes AUPRC/AUROC/ECE
   on the held-out test split (+ the human-labeled set if present) and writes
   `results/fast_lane_evaluation.json`, also recorded as an experiment row in
   the DB.
5. `src/aegis/evaluation/security_curves.py::run_security_curve` → drives a
   live adaptive attacker against `AegisCascade` across configured attack
   budgets and reports real ASR(budget) numbers.
