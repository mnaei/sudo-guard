# Contributing to sudo-safeguard

Thank you for your interest in improving `sudo-safeguard`. Because `sudo-safeguard` sits directly in the Linux `sudo` PAM authentication path, contributions are reviewed against strict **fail-closed security**, **zero-PII hygiene**, **license purity**, and **cryptographic traceability** standards.

## Security Vulnerabilities

**Do not open public issues or pull requests for security vulnerabilities, PAM bypasses, or model evasion chains.**
Please follow the responsible disclosure process in [SECURITY.md](SECURITY.md).

## Repository Layout

- `src/sudo_safeguard/` — Core runtime package (schema, policy, self-protection, audit log, System 1 router, System 2 auditor, daemon, PAM helper, CLI).
- `tests/` — Automated unit, security, and adversarial regression tests.
- `training/v1_data/` — Dataset construction, synthetic red-team generation, and tie-breaking pipelines.
- `training/v1_train/` — Teacher distillation, student training (System 1 + System 2), calibration, export, and evaluation scripts.
- `manifests/` — Cryptographic SHA-256 artifact manifests (`artifacts.sha256`) and end-to-end lineage (`provenance.json`).
- `scripts/audit_release.py` — Zero-tolerance automated release audit gate.
- `docs/` — Evaluation methodology, reproducibility guide, and release documentation.

## Development Setup

1. Use Python 3.11+ with [`uv`](https://docs.astral.sh/uv/) (preferred) or a standard virtual environment:

   ```bash
   uv venv
   uv pip install -e ".[dev]"
   pytest -q
   ```

2. Run the release audit gate locally (code-only mode works without downloaded model weights):

   ```bash
   python3 scripts/audit_release.py --mode code-only
   ```

3. When modifying dataset or model artifacts locally, run the full release gate:

   ```bash
   python3 scripts/audit_release.py --mode full
   ```

## Core Invariants for Pull Requests

Every pull request must uphold the following non-negotiable invariants:

1. **Fail-Closed Always:** Any error, timeout, malformed payload, checksum mismatch, or missing component MUST fall through to standard PAM password authentication (`exit 1` from the PAM helper; `require_password` from the daemon). Never silently approve on error, and never block standard password fallback (no lockout).
2. **Runtime / Training Parity:** The canonical request payload schema (`schema_version`), System 1 text formatter (`format_classifier_text`), and System 2 `SYSTEM_PROMPT` in `src/sudo_safeguard/schema.py` are the single source of truth. Any change that alters model inputs or prompts requires updating the training pipeline, retraining/re-evaluating models, and updating `manifests/provenance.json`.
3. **Zero PII and Zero Secrets:** Never commit personal usernames, hostnames, absolute home paths (`/home/<personal>`), private domains/emails, API keys, tokens, or local secret file paths. Use generic synthetic personas (`alice`, `bob`, `dev`, `ops`, `admin`) and RFC 5737 / RFC 1918 / `example.com` placeholders in tests and datasets.
4. **Defense-in-Depth Self-Protection:** Changes to `self_protect.py`, `pam_helper.py`, `daemon.py`, or `audit_log.py` must include adversarial regression tests covering bypass attempts (symlink swaps, `O_NOFOLLOW`, `sudoedit`, `env_overrides`, `stdin_is_pipe`, `SO_PEERCRED`, log tampering, and artifact SHA-256 mismatch).
5. **Distro-Agnostic & Unprivileged Design:** Do not hardcode distribution-specific usernames, UIDs, or non-standard paths. Keep the daemon CPU-only (`CUDA_VISIBLE_DEVICES=""`) and compatible with strict systemd sandboxing (`PrivateNetwork=yes`, `ProtectHome=yes`, `ProtectSystem=strict`, `NoNewPrivileges=yes`).

## Dataset & Model Contributions

To keep `sudo-safeguard` legally redistributable and fully auditable:

- **Approved Upstream Licenses Only:** Every upstream dataset or base model must carry a permissive open-source license (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, or `CC0-1.0`). Sources with non-commercial (`NC`), share-alike (`SA`), or ambiguous terms are strictly excluded.
- **Zero Cross-Split Leakage:** Evaluation splits (`eval_standard`, `eval_redteam`) and the calibration split (`calib`) must have zero exact or normalized command overlap with `train`, plus template-family separation for red-team evaluation.
- **Full Provenance:** New dataset splits, model weights, calibration files, and evaluation reports must be recorded in `manifests/artifacts.sha256` and linked end-to-end in `manifests/provenance.json` (see [TRACEABILITY.md](TRACEABILITY.md)).

## Licensing

By contributing to `sudo-safeguard`, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE) (see Section 5 of the license).
