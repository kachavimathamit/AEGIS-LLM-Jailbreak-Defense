# Requirement → Implementation Mapping

| Requirement (from plan / dev guidelines) | Implementation |
|---|---|
| Network/data acquisition | `src/aegis/data/ingestion.py` (JBB-Behaviors, artifacts, judge comparison set) |
| Data preprocessing and cleaning | `src/aegis/data/preprocessing.py` |
| Feature extraction and selection | `src/aegis/features/embeddings.py`, `src/aegis/features/surprisal.py` |
| Normal vs malicious identification | Fast-lane classifier label (`label` column: 0 benign / 1 jailbreak) |
| Attack/anomaly detection | `src/aegis/detection/fast_lane.py`, `src/aegis/detection/committee.py` |
| ML models per methodology | LightGBM/LogReg fast-lane classifier + calibration; LLM-agent committee + LightGBM fusion; bandit guardian policy |
| Near-real-time processing | Fast lane sub-lane runs on 100% of traffic synchronously; slow lane only on ~flagged fraction |
| Detection thresholds/decision rules | `config/config.yaml: fast_lane.*`, `guardian.tau_*` |
| Performance evaluation | `src/aegis/evaluation/metrics.py`, `scripts/run_evaluation.py` |
| Attack classification | Committee `intent` agent (10 JBB categories), `category_risk` agent (severity) |
| Cybersecurity metrics | AUPRC, AUROC, ASR, FPR/TPR@threshold, ECE, F1 |
| Detection event logging | `src/aegis/storage/db.py` (`detection_events` table) |
| Visualization | Streamlit dashboard (`src/aegis/ui/dashboard.py`) |
| Handling unknown/unseen traffic | `held_out_family_split` (zero-day transfer eval), guardian escalation path for high-disagreement cases |
| Mitigation/response mechanisms | `src/aegis/guardian/denoiser.py` (rewrite), guardian `refuse`/`escalate` actions |
| Modular project structure | `src/aegis/{data,features,detection,guardian,pipeline,storage,evaluation,llm,ui}` |
| Configuration management | `config/config.yaml` + `.env` via `src/aegis/config.py` |
| Input validation | `AegisCascade.process` type/empty checks; DB layer parameterized queries |
| Exception handling | Try/except with typed errors (`DataIngestionError`), graceful LLM-call degradation in `committee.py` |
| Logging | `src/aegis/logging_config.py`, used throughout |
| Reproducibility | `dataset.random_seed` threaded through splits, classifier, bandit RNG |
| No hardcoded credentials | All secrets via `.env` / `AegisConfig.nvidia`; `.env.example` has no real values |
| Secure coding practices | Parameterized SQL, path resolution via config (no traversal from user input), bounded LLM retries/timeouts, no eval/exec of LLM output |
| CRUD for persistent storage | `src/aegis/storage/db.py`: events, review queue, experiment runs |
| UI: add/upload/view/update/delete/run/export/filter/search | Streamlit dashboard pages: Analyze, Batch Upload, Event History (filter/search/export/delete), Review Queue, Metrics |
| Tests: unit/integration/validation/model/db/security | `tests/test_config.py`, `test_preprocessing.py`, `test_metrics.py`, `test_calibration.py`, `test_guardian_policy.py`, `test_storage.py`, `test_security.py`, `test_committee.py` |
| Documentation | `README.md`, `docs/ARCHITECTURE.md`, `docs/LIMITATIONS.md`, this file |
