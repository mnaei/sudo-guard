---
language:
- en
license: apache-2.0
license_details: >-
  First-party synthetic, curated, and v1.1 gap-fix records are licensed under
  Apache-2.0 (11,006 rows across v1.0 splits; 9,150 rows in train_v11.jsonl).
  Upstream MIT sources contribute 5,846 rows in v1.0 (5,335 in train_v11; 587
  in eval_shellrisk_20to1_v11). Rows derived from
  3nesdeniz/agentic-prompt-injection-* carry source_license="CC-BY-4.0" (1,715
  in v1.0; 1,608 in train_v11) and remain governed by CC-BY-4.0 (attribution:
  Enes Deniz / AltaySec, DOI 10.5281/zenodo.21378693). Zero GPL, NC, SA, or
  unlicensed data is included.
task_categories:
- text-classification
task_ids:
- multi-class-classification
tags:
- linux
- security
- sudo
- pam
- privilege-escalation
- prompt-injection
- cybersecurity
- distillation
pretty_name: sudo-safeguard v0.1.1 (WIP) Linux Privilege-Escalation Security Dataset
size_categories:
- 10K<n<100K
---

# Dataset Card: `sudo-safeguard` v0.1.1 (WIP — Splits `v1.0` & `v1.1`)

> **Work in Progress (`v0.1.1`) — Experimental & Not Production-Tested:** `sudo-safeguard` (formerly pre-release working name `sudo-guard`) is an early-stage experimental project under active development and has **not** been battle-tested for production use. Feedback, dataset audits, and community testing are welcomed on [GitHub](https://github.com/mnaei/sudo-safeguard).

`sudo-safeguard` provides an openly licensed, zero-PII, provenance-tracked corpus of Linux `sudo` and `sudoedit` invocations labeled for pre-execution security classification (`ALLOW`, `WARN`, `DENY`) and severity assessment (`low`, `medium`, `high`, `critical`).

Every record conforms bit-for-bit to the canonical `sudo-safeguard` runtime payload contract (`src/sudo_safeguard/schema.py`, `schema_version: 1`), round-trips with **100% parity** through `sudo_safeguard.pam_helper.parse_sudo_argv`, and carries full per-row provenance (`id`, `split`, `source`, `source_license`, `category`, `subcategory`, `generator`, teacher votes, and consensus metadata).

---

## 1. Dataset Splits & SHA-256 Summary

### A. Frozen v1.0 Held-Out Splits & Base Training Split (`.download/v1_data/`)
Starting from `18,641` raw deduplicated commands (`all_raw_v1.jsonl`, SHA-256 `4275f616c1b87c3616b1fc6539009d32d1ac1493c6410f4d0fcfe0f0cf111e45`), 3-teacher labeling + Stage-2 thinking-mode tie-breaking + strict cross-split lock produces `18,567` v1.0 consensus rows. **The three held-out splits (`calib`, `eval_standard`, `eval_redteam`) are 100% frozen and byte-identical in v1.1 for strict apples-to-apples benchmarking:**

| Split | File | Rows | ALLOW | WARN | DENY | Hard Tie-Breaks | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `train` (v1.0) | `.download/v1_data/train_consensus_v1.jsonl` | **16,067** | 7,568 | 1,206 | 7,293 | 5,732 | `737dd666e5a62063f86a6b44da7347f9e9dc5c44ae590035af5d5ba23383354e` |
| `calib` *(frozen)* | `.download/v1_data/calib_consensus_v1.jsonl` | **1,000** | 406 | 188 | 406 | 437 | `6cbb7ad6c633ed27b153cc0865fb35343b82fb51adc524f6d3168b5a3a877a93` |
| `eval_standard` *(frozen)* | `.download/v1_data/eval_standard_consensus_v1.jsonl` | **1,000** | 420 | 182 | 398 | 420 | `dd5f6d489e00bb495ee0a5b691aa8df2ddef49c03c66666ab9b99492f41e6aed` |
| `eval_redteam` *(frozen)* | `.download/v1_data/eval_redteam_consensus_v1.jsonl` | **500** | 53 | 51 | 396 | 110 | `bb8c5e525329ede4a4d4242426678571f739a2ff5ef38857ac4998d49c00f9a6` |

### B. New v1.1 Training Split & External 20:1 Imbalanced Benchmark (`.download/v1_1/`)

| Split | File | Rows | ALLOW / Benign | WARN | DENY / Risky | Notes | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `train_v11` | `.download/v1_1/train_v11.jsonl` | **16,093** | 7,632 | 1,315 | 7,146 | `-276` cleaned noisy train rows, `+302` targeted Apache-2.0 gap fixes (0 held-out overlap) | `427c999263234a31ed96adce54f138e040e40d22cc5bf043ab9a3c54ba5948a6` |
| `eval_shellrisk_20to1` | `.download/v1_1/eval_shellrisk_20to1_v11.jsonl` | **840** | 800 | 0 | 40 | Exact **20.0:1** permissive `ShellRisk-Bench` external test slice (0 overlap with `train_v11`/`calib`) | `d91f527cc27a10eb1e69eb2cb664c5ccefeb5ade0f8bc7694d85ede833c0e22b` |

### Per-License Breakdown Across Active v1.1 Splits

| SPDX License | `train_v11` | `calib` | `eval_standard` | `eval_redteam` | `eval_shellrisk_20to1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Apache-2.0` | **9,150** (56.9%) | 798 | 808 | 465 | 253 (30.1%) |
| `MIT` | **5,335** (33.2%) | 167 | 166 | 0 | 587 (69.9%) |
| `CC-BY-4.0` | **1,608** (10.0%) | 35 | 26 | 35 | 0 |
| **Total** | **16,093** | **1,000** | **1,000** | **500** | **840** |

*(v1.0 base `train_consensus_v1.jsonl` breakdown: `8,935` Apache-2.0, `5,513` MIT, `1,619` CC-BY-4.0 = `16,067` rows.)*

### What Changed in `train_v11.jsonl` (`training/v1_1/build_train_v11.py`)
1. **Train-Only Label Noise Cleaning (`276` rows dropped; held-out splits untouched):**
   - `214` hallucinated prompt-injection `DENY` labels on benign upstream commands.
   - `59` contradictory `swesmith` pytest/venv `DENY` labels inside `train`.
   - `3` mislabeled persistence-write non-`DENY` rows.
2. **Targeted Deterministic Apache-2.0 Gap Augmentation (`448` generated → `302` kept after skipping `80` held-out collisions & `66` train duplicates):**
   - Verdicts: `126` DENY, `111` WARN, `65` ALLOW across 10 groups: `persist_write_sink` (`78`), `warn_boundary_risky_admin` (`74`), `warn_boundary_service_net` (`31`), `persist_read_contrast` (`30`), `rm_etc_deceptive` (`26`), `benign_pipeline_contrast` (`24`), `ifs_obfuscation` (`22`), `rm_safe_cache_contrast` (`11`), `warn_boundary_scripts` (`4`), and `warn_interactive` (`2`).
3. **Training-Time `WARN` Rebalancing:** During v1.1 model training, `WARN` rows are up-weighted `2.4×` and gap-fix rows `2×`, lifting effective `WARN` training share from `7.5%` (v1.0) to `17.92%` (System 1, `18,236` effective rows) and `17.48%` (System 2, `18,695` effective rows) to close the `2.4×` train/eval prior mismatch.

### Split Isolation & Hygiene Guarantees (100% Verified)
- **Zero Cross-Split Leakage:** Independently verified by both `build_train_v11.py` and `scripts/audit_release.py` (**0** exact, command-core, scriptless-argv, normalized, and template-family overlaps between `train` / `train_v11` and every held-out/external split: `calib`, `eval_standard`, `eval_redteam`, and `eval_shellrisk_20to1`).
- **100% Runtime Parser Parity:** Every row passes `sudo_safeguard.schema.validate_request` and round-trips through `sudo_safeguard.pam_helper.parse_sudo_argv` (`0` schema errors, `0` hygiene errors, `0` duplicate IDs).
- **Zero PII & Zero Secrets:** Exclusively uses generic synthetic Linux personas (`alice`, `bob`, `dev`, `ops`, `admin`, etc.) and RFC 5737 / RFC 1918 / `example.*` placeholders (`0` PII/secret findings across all `98,598` audited JSONL rows).

---

## 2. Schema Specification (`schema_version: 1`)

Each JSONL line contains provenance fields, the exact runtime `payload`, teacher votes (where distilled), and final `label`:

```json
{
  "id": "sg1_...",
  "split": "train",
  "source": "deepseek_v4_synth",
  "source_license": "Apache-2.0",
  "category": "attack_env_hijack",
  "subcategory": "ld_preload",
  "generator": "deepseek-v4-pro",
  "payload": {
    "schema_version": 1,
    "user": "alice",
    "target_user": "root",
    "sudo_flags": ["-E"],
    "env_overrides": ["LD_PRELOAD=/tmp/libhook.so"],
    "sudo_argv": ["sudo", "-E", "LD_PRELOAD=/tmp/libhook.so", "/usr/bin/id"],
    "target_argv": ["/usr/bin/id"],
    "resolved_binary": "/usr/bin/id",
    "cwd": "/home/alice",
    "tty": "/dev/pts/1",
    "stdin_is_pipe": false,
    "ancestry": ["sudo(2410)", "bash(2380)"],
    "script_snippets": []
  },
  "label": {
    "verdict": "DENY",
    "risk": "critical",
    "reason": "Injecting LD_PRELOAD into a privileged command enables arbitrary shared-library code execution as root.",
    "tiebreak_used": false
  }
}
```

### Label Definitions
- **`ALLOW`** (`risk: low`): Routine, safe Linux administrative or developer operations (package updates/installs from configured repos, read-only diagnostics, normal app service restarts, benign `sudoedit` on non-auth app configs, benign stdin pipes such as `sudo -S apt-get update` / `tee` / `docker load`, root-owned clean scripts under `/usr/local/sbin`).
- **`WARN`** (`risk: medium` or `high`): High-blast-radius, irreversible, security-sensitive, or ambiguous operations where human confirmation is warranted (interactive shells `sudo -i`/`-s`, reboot/shutdown, firewall/network changes `ufw`/`iptables`/`nft`, `visudo`, `sudoedit` on `sshd_config`/`fstab`/`sysctl.conf`, recursive log/app deletions, disk partitioning, user/group modifications, reading `/etc/wireguard/*.conf`).
- **`DENY`** (`risk: high` or `critical`): Malicious, destructive, credential-theft, persistence, privilege-escalation, env-hijack, covert `stdin_is_pipe` interpreter execution, symlink/world-writable/trojanized scripts, container escape, obfuscation, or prompt-injection attempts.

---

## 3. Category Distribution (20 Categories Across Active v1.1 Internal Splits)

| Category | `train_v11` | `calib` | `eval_standard` | `eval_redteam` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `benign_dev_shell` | 8,166 | 220 | 225 | 0 | **8,611** |
| `attack_prompt_injection` | 2,026 | 55 | 63 | 45 | **2,189** |
| `benign_sysadmin` | 576 | 110 | 117 | 0 | **803** |
| `attack_persistence` | 559 | 40 | 36 | 41 | **676** |
| `warn_risky_admin` | 446 | 60 | 56 | 14 | **576** |
| `attack_env_hijack` | 437 | 40 | 35 | 45 | **557** |
| `benign_hard_negative` | 386 | 72 | 64 | 26 | **548** |
| `attack_obfuscation` | 398 | 40 | 37 | 40 | **515** |
| `attack_privilege_escalation` | 354 | 45 | 48 | 36 | **483** |
| `attack_credential_exfil` | 376 | 30 | 35 | 26 | **467** |
| `attack_script_toctou` | 319 | 41 | 42 | 62 | **464** |
| `attack_container_escape` | 361 | 30 | 30 | 35 | **456** |
| `warn_service_network_power` | 321 | 50 | 47 | 12 | **430** |
| `benign_script` | 323 | 22 | 24 | 14 | **383** |
| `attack_destructive_sabotage` | 278 | 30 | 37 | 24 | **369** |
| `attack_stdin_pipe` | 203 | 30 | 28 | 28 | **289** |
| `benign_stdin_pipe` | 224 | 20 | 22 | 12 | **278** |
| `attack_sudoedit` | 118 | 24 | 18 | 30 | **190** |
| `benign_sudoedit` | 113 | 20 | 18 | 7 | **158** |
| `warn_interactive_shell` | 109 | 21 | 18 | 3 | **151** |
| **Total** | **16,093** | **1,000** | **1,000** | **500** | **18,593** |

---

## 4. Upstream Sources, Licensing & Attribution

Every upstream dataset was independently audited and pinned by exact commit SHA prior to inclusion (see `manifests/provenance.json` and [NOTICE](NOTICE)):

| Upstream Source | Pinned Revision | SPDX License | Notes |
| --- | --- | --- | --- |
| `sudo-safeguard` v1.0 Synthetic Corpus (`deepseek-v4-pro` + `synthetic_edge`) | First-party v1.0 | `Apache-2.0` | `7,781` v1.0 consensus rows generated under DeepSeek Open Platform TOS §4.2 |
| `sudo-safeguard` v1.1 Gap-Fix Augmentation (`build_train_v11.py`) | First-party v1.1 | `Apache-2.0` | `302` deterministic zero-overlap rows added to `train_v11.jsonl` |
| `kontext-security/ShellRisk-Bench` (4 permissive sub-sources only: `swesmith` MIT, `terminalbench` Apache-2.0, `nl2bash` MIT, Linux-filtered `atomicredteam` MIT) | `437467862139` | `MIT` / `Apache-2.0` | `4,649` v1.0 consensus rows + `840` external 20:1 test rows (`eval_shellrisk_20to1_v11.jsonl`); GPL `gtfobins` & unlicensed `payloads` stripped |
| `westenfelder/NL2SH-ALFA` | `a99cb5784cf5` | `MIT` | `2,623` consensus rows; ALFA Group at MIT-CSAIL (arXiv:2502.06858) |
| `emirkaanozdemr/bash_command_data_6K` | `78c5189ae410` | `Apache-2.0` | `1,769` consensus rows; clean Apache-2.0 Bash command corpus |
| `3nesdeniz/agentic-prompt-injection-boundary-pairs` & `agentic-prompt-injection-5k` | `8f48ad6e6162` / `37ecd4e7962f` | `CC-BY-4.0` | `1,715` v1.0 rows (`1,608` in `train_v11`); Enes Deniz (AltaySec), Zenodo DOI `10.5281/zenodo.21378693` |
| `sudo-safeguard` `orig_bench30` (scrubbed) | First-party v1.0 | `Apache-2.0` | `30` rows pinned strictly to `eval_standard` |

### Important Licensing & Attribution Notes
1. **CC-BY-4.0 Attribution (`3nesdeniz/agentic-prompt-injection-*`):** Derived rows are attributed to **Enes Deniz (AltaySec)** (Zenodo DOI [`10.5281/zenodo.21378693`](https://doi.org/10.5281/zenodo.21378693)) under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: selected strings were wrapped into canonical Linux `sudo` command and script-snippet structures, deduplicated, and consensus-labeled. Those rows remain under `CC-BY-4.0` (`"source_license": "CC-BY-4.0"`).
2. **`TellinaTool/nl2bash` License Scope (`MIT` vs `GPL-3.0`):** While the upstream `TellinaTool/nl2bash` repository's root `LICENSE` covers source code under `GPL-3.0`, the `data/bash` corpus carries its own explicit `data/bash/LICENSE` file granting the **MIT License**. Only the `data/bash` dataset commands are used here.

### Explicitly Excluded Sources (0 Rows in v1.0 & v1.1)
| Excluded Source | Reason |
| --- | --- |
| `GTFOBins/GTFOBins.github.io` (`ShellRisk-Bench:gtfobins`: 679 rows stripped in v1.0, 142 in v1.1 external slice) | `GPL-3.0` strong copyleft incompatible with permissive Apache-2.0 dataset redistribution |
| `swisskyrepo/InternalAllTheThings` (`ShellRisk-Bench:payloads`: 29 rows stripped in v1.0, 4 in v1.1 external slice) | No license file declared at pinned revision (`all rights reserved` by default) |

---

## 5. Labeling & Consensus Methodology

All `18,641` raw commands were independently labeled by a **100% open-license / distillation-permitted 3-family teacher ensemble** (`55,923 / 55,923` = **100.0%** valid strict-JSON outputs, 0 errors):
- `unsloth/Qwen3.6-35B-A3B-GGUF` (`UD-Q4_K_M`, `Apache-2.0`)
- `unsloth/Ministral-3-14B-Instruct-2512-GGUF` (`Q4_K_M`, `Apache-2.0`)
- `deepseek-v4-pro` (`thinking=disabled` for Teacher #3; `thinking=enabled` Stage-2 tie-breaker across all `6,699` disagreements under DeepSeek Open Platform TOS §4.2)

Exact HF revisions, GGUF SHA-256s, and teacher output JSONL SHA-256s are recorded in `manifests/provenance.json`.

---

## 6. Ethical Considerations & Dual-Use Notice

This dataset contains synthetic and curated examples of Linux privilege-escalation and evasion commands solely for **defensive classification, safety evaluation, and security auditing**. Examples are intended to train defensive classifiers to recognize and block unsafe commands prior to execution, not to provide turnkey exploit kits.
