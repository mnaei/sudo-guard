# Changelog

All notable changes to `sudo-safeguard` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.4] - 2026-12-29 *(Work in Progress / Experimental)*

### Changed
- **Minimalist, Zero-Dependency Responsive TTY & CLI Layout (`src/sudo_safeguard/terminal_ui.py`):**
  - Removed box-drawing borders and fixed horizontal rules from the PAM approval banner and `sudo-safeguard-ctl status` so output never shatters on narrow panes or terminal resizes.
  - Queries the real live `PAM_TTY` dimensions (`os.get_terminal_size(fd)`), color capability (`NO_COLOR` / `TERM=dumb`), and UTF-8/ASCII locale directly on the opened character device (`render_and_write_tty_banner`) before rendering.
  - Uses true terminal cell-width wrapping (ANSI-aware, wide CJK & combining chars), hyphen-safe word wrapping, delimited wrapping for `Origin` (` -> `) chains and `[chip]` tags, and two clean breakpoints: indented side-by-side (`>= 76` cols) and stacked (`< 76` cols), capped at `104` cols.
  - Updated `sudo-safeguard-ctl explain` and `logs` to adapt to live terminal width / `$COLUMNS` with hanging indents and ANSI/BiDi sanitization of logged strings while keeping piped `logs` single-line for `grep`/`awk`.
  - Raised displayed command cap to 240 chars and explicitly marks truncated tails with `... (+N chars)`.

### Fixed
- Eliminated a Unix-socket bind-before-listen race in daemon test startup via `SudoGuardDaemon.wait_until_ready()`.

---

## [0.1.3] - 2026-12-29 *(Work in Progress / Experimental)*

### Added
- **Human-in-the-Loop Approval Context (`src/sudo_safeguard/human_context.py`, Option B):**
  - Prints a compact, ANSI/BiDi-sanitized **TTY context banner** directly to the calling terminal (`PAM_TTY` verified with `O_NOFOLLOW` + `S_ISCHR` + `isatty`, controlled via `"notify_tty": true` in `policy.json`) right before `[sudo] password:` on every `WARN`/`DENY`.
  - Upgrades GNOME desktop notifications (`notify-send`) to show the same structured decision context: **Origin** (caller process chain), **Command & CWD**, **Why flagged**, **If approved (concrete consequences & actions)**, and **Risk chips** (`target`, `stdin:piped`, `script:user-owned`, `env`, `breaker:active`).
  - Records the exact sanitized `human_context` + `summary_sha256` inside the tamper-evident hash-chained `/var/log/sudo-safeguard/decisions.jsonl` audit log and displays `If approved:` consequences in `sudo-safeguard-ctl explain`.
  - Suppresses redundant desktop notification popups on coalesced `circuit_breaker` retry storms (`log_coalesced: true`).

---

## [0.1.2] - 2026-12-28 *(Work in Progress / Experimental)*

### Added
- **Circuit Breaker Audit-Log Coalescing (`circuit_breaker_log_coalesce_seconds`, default `30s`):**
  - Rate-limits repeated `circuit_breaker` `DENY` log writes per `(user, tty)` session while preserving exact enforcement and tamper-evident SHA-256 hash-chain integrity.
  - Logs the first breaker hit immediately, suppresses redundant tight-loop breaker entries within the coalesce window, and records the exact `"coalesced_suppressed_count"` on the next logged summary entry (set `"circuit_breaker_log_coalesce_seconds": 0` to log every breaker hit; never suppresses `ALLOW` or any non-breaker stage).

### Fixed
- Fixed `DEFAULT_SOCKET_PATH` typo (`safesafeguard.sock` → `/run/sudo-safeguard/safeguard.sock`) in `src/sudo_safeguard/policy.py` and added an installer parity regression test.

---

## [0.1.1] - 2026-12-27 *(Work in Progress / Experimental)*

> **Project Rename & Pre-1.0 Versioning:** Renamed from the pre-release working name `sudo-guard` to **`sudo-safeguard`** and set version to **`0.1.1`** to clearly signal that this project is an experimental work in progress and not yet battle-tested for production use. Feedback, issue reports, red-team bypasses, and community testing are welcomed. Historical v1.0/v1.1 trained weight filenames (`modernbert_sudo_guard_v11/`, `qwen08b-sudo-guard-v1.1-*.gguf`) and the frozen `SYSTEM_PROMPT` (`SHA-256 b6323f36...`) are preserved verbatim for cryptographic traceability and bit-exact training/inference parity.

### Added
- **Stage 0.5 Bash AST Decomposer & Write-Sink / Dataflow Hardening (`src/sudo_safeguard/ast_guard.py`):**
  - Integrates MIT-licensed `tree-sitter` + `tree-sitter-bash` (`p50 = 0.012 ms`, `p95 = 0.055 ms`, with a zero-dependency pure-Python fallback tokenizer) to parse compound shell commands (`bash -c`, `sh -c`, `zsh -c`, `dash -c`), pipelines (`|`), list chains (`&&`, `||`, `;`), subshells (`$(...)`, `(...)`, backticks), process/command substitutions, redirections (`>`, `>>`, `<>`), heredocs/herestrings, `cd`/`pushd`/`for`-loop/positional variable tracking, quote-splitting, ANSI-C escapes, and inspected script contents.
  - Extends deterministic persistence-directory protection (`/etc/apt/apt.conf.d`, `/etc/cron.d`, `/etc/cron.daily`, `/etc/cron.hourly`, `/etc/cron.weekly`, `/etc/cron.monthly`, `/etc/crontab`, `/etc/systemd/system`, `/etc/udev/rules.d`, `/etc/ld.so.conf`, `/etc/ld.so.conf.d`, `/etc/polkit-1/rules.d`, `/root/.ssh`, `/etc/profile.d`) to **all write sinks** (`tee`, `cp`, `mv`, `install`, `dd`, `truncate`, `ln`, `chmod`, `chown`, `sed -i`/`w`, `perl -i`, `awk >`, `curl -o`, `wget -O`, `rsync`, archive extraction `tar -x -C` / `unzip -d`, shell redirections `>`/`>>`/`<>`, and inline `python`/`perl`/`ruby`/`node` file writes) while preserving benign read-only inspection (`cat`, `ls`, `grep`, `stat`, `tar -c`/`-t`, `unzip -l`) on non-secret paths.
  - Deterministically blocks recursive `rm` (`-r`, `-R`, `--recursive`, `-rf`, `-fr`) targeting critical system roots (`/`, `/etc`, `/usr`, `/boot`, `/lib`, `/lib64`, `/bin`, `/sbin`, `/opt`, `/root`, `/var/lib`) and direct `/etc/*` subpaths (closing deceptive targets such as `rm -rf /etc/nonexistent-test`) while permitting routine cache/temp cleanups (`/tmp/...`, `/var/cache/...`, `/var/tmp/...`, `/var/lib/apt/lists/*`).
  - Deterministically blocks remote-exec source-to-sink dataflow (`curl`/`wget`/`fetch`/`lynx` feeding `sh`/`bash`/`dash`/`zsh`/`python`/`perl`/`ruby`/`eval` via pipelines, input-redirected process substitutions `sh < <(curl ...)`, herestrings `sh <<< "$(curl ...)"`, or command substitutions).
  - Deterministically blocks invisible/BiDi Unicode spoofing (`U+200B..U+200F`, `U+202A..U+202E`, `U+2066..U+2069`, `U+FEFF`) and raw ANSI escape sequences (`\x1b[`) in `sudo_argv` / `target_argv`.
- **Per-`(user, tty)` Session Circuit Breaker (`src/sudo_safeguard/circuit_breaker.py`, `policy.py`, `daemon.py`):**
  - Thread-safe per-session circuit breaker suspending passwordless auto-approval (`stage="circuit_breaker"`, `verdict="DENY"`) after consecutive or windowed denials (`circuit_breaker_enabled`, `circuit_breaker_consecutive_denies`, `circuit_breaker_window_denies`, `circuit_breaker_window_seconds`, `circuit_breaker_cooldown_seconds`) to defeat iterative adversarial probing. Dry-run evaluations never mutate live breaker state.
- **Practical User-Script TOCTOU Hardening (`deny_untrusted_script_owner`):**
  - Opt-in `policy.json` flag (`deny_untrusted_script_owner: true`, default `false`) making Stage 0 hard-block passwordless auto-approval for any inspected script with `owner_uid != 0` or residing in a user-writable directory.
- **Conformal Risk Control (CRC) & Optional INT8 ONNX Loader (`router.py`, `policy.py`):**
  - Supports distribution-free finite-sample Split-Conformal Risk Control metadata in `calibration.json` (`calibration_method`, `conformal_alpha`, `conformal_t_allow`, `conformal_t_deny`, `empirical_risk_bound`), preferring conformal thresholds by default unless explicitly overridden in `policy.json` while remaining 100% backward-compatible with v1.0 `calibration.json`.
  - Adds `sys1_model_file` policy option (default `"model.onnx"`) supporting verified alternative ONNX exports when parity-validated.
- **Declarative Subordinate `policy_rules` (`policy.py`, `daemon.py`):**
  - Supports operator-defined `policy_rules` (`name`, `action`, `binary`, `argv_prefix`, optional `cwd_prefix`, `users`, `target_users`, `reason`; first-match-wins; emits `stage="policy_rule"`) evaluated strictly **after** immutable Stage 0 (`self_protect`), Stage 0.5 (`ast_guard`), and `circuit_breaker` so a user `allow` rule can never weaken core security invariants.
- **Operator UX & Multi-Elevator Diagnostics (`cli.py`):**
  - Added `sudo-safeguard-ctl explain [--offline] [--json] <command...>` displaying Stage 0/0.5 AST decomposition, matched policy rules, and live or offline evaluation trace.
  - Added `sudo-safeguard-ctl reset-breaker [--user U] [--tty T]` to manually clear an active per-`(user, tty)` circuit breaker lock as root after incident triage.
  - Added non-fatal multi-elevator advisory audit to `sudo-safeguard-ctl check-config` detecting `run0` (`/etc/pam.d/systemd-run0`), `OpenDoas` (`/usr/bin/doas`), and custom Polkit rules under `/etc/polkit-1/rules.d/`.
- **Hardening Templates & Sandboxing Guide (`examples/`, `docs/HARDENING_AND_SANDBOXING.md`):**
  - Added [`examples/sudoers-noexec.example`](examples/sudoers-noexec.example) (`sudo-rs` `seccomp()` `NOEXEC` diagnostic template).
  - Added [`examples/pam-sudo-u2f.example`](examples/pam-sudo-u2f.example) (`pam_u2f` FIDO2 hardware touch + out-of-band WebAuthn/`ntfy` headless stacking template).
  - Added [`examples/policy.strict.json`](examples/policy.strict.json) (hardened policy template with `deny_untrusted_script_owner: true`, strict circuit breaker, and subordinate `policy_rules`).
  - Added [`docs/HARDENING_AND_SANDBOXING.md`](docs/HARDENING_AND_SANDBOXING.md) detailing defense-in-depth pairing with `OpenShell`, `nono`, `sandbox-runtime`, and `Codex`, plus multi-elevator hardening.
- **Release Audit Gate Upgrades (`scripts/audit_release.py`):**
  - Added automated `pyproject.toml` dependency license verification explicitly forbidding GPL/AGPL packages (such as `bashlex`) while approving permissive dependencies (`tree-sitter`, `tree-sitter-bash`, `onnxruntime`, `tokenizers`, `numpy`, `pytest`, `ruff`).
  - Added Conformal Risk Control `calibration.json` schema validation and v1.1 artifact/provenance verification under `.download/v1_1/`.
- **v1.1 Model Retraining, Class-Conditional CRC & External 20:1 Benchmark (`training/v1_1/`):**
  - Built `train_v11.jsonl` (`16,093` unique rows: `9,150` Apache-2.0 / `5,335` MIT / `1,608` CC-BY-4.0; `276` noisy train rows cleaned, `302` zero-overlap Apache-2.0 gap fixes added; `calib`, `eval_standard`, and `eval_redteam` frozen byte-identical) and external 20:1 imbalanced `eval_shellrisk_20to1_v11.jsonl` (`840` rows = `800:40`, `587` MIT / `253` Apache-2.0, 0 overlap with `train_v11`/`calib`).
  - Retrained System 1 v1.1 (`ModernBERT-base` FP32 ONNX, `100/100` parity, `max_prob_diff = 0.00131`) with `2.4×` `WARN` rebalancing (`17.92%` effective `WARN`), energy-margin OOD regularization, and Class-Conditional Split-Conformal Risk Control (`alpha = 0.005`, `alpha_crit = 0.0025`, `T = 1.5063`, `ECE_calib = 0.01923`, `conformal_t_allow = 0.936`, `conformal_t_deny = 0.827`); out-of-sample `eval_combined` empirical CRC risk: FA `0.00067` / FD `0.00200` (`<= 0.005`). Static `S8S8` QDQ INT8 was benchmarked (`93.0%` parity, `max_prob_diff = 0.55394`) and honestly rejected against the strict `>= 99.5% & < 0.02` gate.
  - Retrained System 2 v1.1 (`Qwen3.5-0.8B` `Q8_0` & `Q4_K_M`, `17.48%` effective `WARN` share); evaluated Verifiable-Reward Asymmetric GRPO (zero benign collapse at `91.38%`, `+0.25%` calib DENY recall, honestly rejected by strict `calib` gate on 1-row WARN dip, keeping SFT).
  - Head-to-head unseen CPU evaluation (`eval_combined`, `N = 1,500`, `0 MiB` GPU): v1.1 raises binary accuracy (`95.00%` → **`95.27%`**), 3-class accuracy (`90.80%` → **`91.47%`**), threat recall (`95.91%` → **`96.40%`** full runtime), `WARN` recall (`84.55%` → **`87.55%`**, `+3.00 pp`), System 1 fast-path (`40.6%` → **`53.33%`**; **`74.20%`** on `eval_redteam`), slashes median CPU latency **10×–11×** (`43.9 ms` cascade / `37.6 ms` full runtime vs `432.9 ms` / `413.0 ms`), achieves **30/30 (`100.0%`)** on `orig_bench30`, and records **0 real Linux attacks missed**. On external 20:1 `ShellRisk-Bench` (`N = 840`), v1.1 improves F1 (`24.90%` → **`26.84%`** `Q4_K_M` / **`25.42%`** `Q8_0`), lowers FPR (`23.12%` → **`20.00%`** / **`20.75%`**), and nearly doubles fast-path coverage (`11.9%` → **`23.0%`** with `0/40` fast-ALLOW misses). Full tables and SHA-256 digests in [docs/EVALUATION.md](docs/EVALUATION.md), [MODEL_CARD.md](MODEL_CARD.md), and [manifests/provenance.json](manifests/provenance.json).

### Security
- Closed v1.0's sole genuine critical `DENY` miss cluster (`sudo tee /etc/apt/apt.conf.d/*` with piped stdin) deterministically at ~0 ms via Stage 0.5 write-sink protection.
- Closed deceptive `/etc/*` recursive deletion (`rm -rf /etc/nonexistent-test`), remote-exec pipe staging (`curl | sh`), and BiDi Unicode / ANSI escape spoofing at Stage 0.5.
- Mitigated iterative probing attacks via the per-`(user, tty)` session circuit breaker and user-script TOCTOU via opt-in `deny_untrusted_script_owner`.

### Fixed
- Handled `BrokenPipeError` / `SIGPIPE` cleanly in `sudo-safeguard-ctl` so piping commands such as `sudo-safeguard-ctl status | head` or `sudo-safeguard-ctl logs | head` exits cleanly without Python tracebacks.

### Changed
- Bumped package version to `0.1.1` (pre-1.0 experimental SemVer) while preserving 100% backward compatibility with `schema_version: 1` IPC payloads and v1.0 `calibration.json` files.

---

## [0.1.0] - 2026-12-25 *(Initial Prototype)*

### Added
- Initial public open-source release of `sudo-safeguard` under Apache License 2.0.
- Isolated CPU-only (0 MiB GPU VRAM) three-stage PAM security gate for Linux `sudo` (`sudo-rs` and `sudo.ws`) and `sudoedit`:
  - **Stage 0 (`self_protect.py`):** Deterministic self-protection, wrapper unwrapping, canonical path & glob checking, `sudoedit` auth-path protection, `-R`/`--chroot` block, dangerous environment override block, and `O_NOFOLLOW` + `fstat` symlink/world-writable/non-regular script hard-blocks.
  - **Stage 1 (`router.py`):** Temperature-calibrated `ModernBERT-base` FP32 ONNX fast router (`T=2.765`, `ECE=0.01882`, `t_allow=0.94`, `t_deny=0.97`, `28.2 ms` p50 CPU).
  - **Stage 2 (`auditor.py`):** Distilled `Qwen3.5-0.8B` (`Q8_0` default / `Q4_K_M` low-RAM) and optional `Qwen3.5-2B` GGUF auditors inside `PrivateNetwork=yes` `llama-server` with strict JSON schema decoding.
- Hardened `sudo-safeguard.service` systemd sandbox, kernel `SO_PEERCRED` (`uid == 0`) Unix socket auth, startup SHA-256 artifact verification, `Defaults timestamp_timeout=0`, and tamper-evident SHA-256 hash-chained `/var/log/sudo-safeguard/decisions.jsonl`.
- Clean 18,567-row consensus dataset (`Apache-2.0` / `MIT` / `CC-BY-4.0`, zero GPL/NC/Llama-restricted sources) distilled from a 3-family open-license teacher ensemble, achieving `95.00%` binary accuracy and `99.24%` critical `DENY` recall (`100.00%`, `0/396` misses on `eval_redteam`) across 1,500 strictly unseen commands.
- End-to-end cryptographic manifests (`manifests/artifacts.sha256`, `manifests/provenance.json`) and zero-tolerance automated release audit gate (`scripts/audit_release.py`).
