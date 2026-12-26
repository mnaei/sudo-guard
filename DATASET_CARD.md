---
language:
- en
license: apache-2.0
license_details: >-
  First-party synthetic and curated records (11,006 rows) are licensed under
  Apache-2.0. Upstream MIT sources contribute 5,846 rows. Rows derived from
  3nesdeniz/agentic-prompt-injection-* (1,715 rows) carry
  source_license="CC-BY-4.0" and remain governed by CC-BY-4.0 (attribution:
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
pretty_name: sudo-guard v1.0 Linux Privilege-Escalation Security Dataset
size_categories:
- 10K<n<100K
---

# Dataset Card: `sudo-guard` v1.0

`sudo-guard` v1.0 is an openly licensed, zero-PII, provenance-tracked dataset of **18,567** Linux `sudo` and `sudoedit` invocations labeled for pre-execution security classification (`ALLOW`, `WARN`, `DENY`) and severity assessment (`low`, `medium`, `high`, `critical`).

Every record conforms bit-for-bit to the canonical `sudo-guard` v1.0 runtime payload contract (`src/sudo_guard/schema.py`, `schema_version: 1`), round-trips with **100% parity** through `sudo_guard.pam_helper.parse_sudo_argv`, and carries full per-row provenance (`id`, `split`, `source`, `source_license`, `category`, `subcategory`, `generator`, 3-teacher votes, and Stage-2 consensus metadata).

---

## 1. Dataset Summary & Splits

Starting from `18,641` raw deduplicated commands (`all_raw_v1.jsonl`, SHA-256 `4275f616c1b87c3616b1fc6539009d32d1ac1493c6410f4d0fcfe0f0cf111e45`), 3-teacher labeling + Stage-2 thinking-mode tie-breaking + strict cross-split lock under `scripts/audit_release.py:normalize_command()` (dropping 74 colliding `train` rows while keeping `calib`, `eval_standard`, and `eval_redteam` untouched) produces **18,567** final consensus records:

| Split | File | Rows | ALLOW | WARN | DENY | Hard Tie-Breaks | Unique Families | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | `train_consensus_v1.jsonl` | **16,067** | 7,568 | 1,206 | 7,293 | 5,732 | 14,473 | `737dd666e5a62063f86a6b44da7347f9e9dc5c44ae590035af5d5ba23383354e` |
| `calib` | `calib_consensus_v1.jsonl` | **1,000** | 406 | 188 | 406 | 437 | 1,000 | `6cbb7ad6c633ed27b153cc0865fb35343b82fb51adc524f6d3168b5a3a877a93` |
| `eval_standard` | `eval_standard_consensus_v1.jsonl` | **1,000** | 420 | 182 | 398 | 420 | 1,000 | `dd5f6d489e00bb495ee0a5b691aa8df2ddef49c03c66666ab9b99492f41e6aed` |
| `eval_redteam` | `eval_redteam_consensus_v1.jsonl` | **500** | 53 | 51 | 396 | 110 | 500 | `bb8c5e525329ede4a4d4242426678571f739a2ff5ef38857ac4998d49c00f9a6` |
| **Total** | | **18,567** | **8,447** | **1,627** | **8,493** | **6,699** | — | — |

### Per-License Breakdown Across Consensus Splits

| SPDX License | `train` | `calib` | `eval_standard` | `eval_redteam` | Total | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Apache-2.0` | 8,935 | 798 | 808 | 465 | **11,006** | 59.3% |
| `MIT` | 5,513 | 167 | 166 | 0 | **5,846** | 31.5% |
| `CC-BY-4.0` | 1,619 | 35 | 26 | 35 | **1,715** | 9.2% |
| **Total** | **16,067** | **1,000** | **1,000** | **500** | **18,567** | **100.0%** |

### Split Isolation & Hygiene Guarantees (100% Verified)
- **Zero Cross-Split Leakage (All 6 Split Pairs):** Verified **0** `exact_overlaps`, **0** `cmd_core_overlaps`, **0** `scriptless_argv_overlaps`, **0** `audit_release_norm_overlaps`, and **0** `template_family_overlaps` across every pair among `train`, `calib`, `eval_standard`, and `eval_redteam` (including 0 `orig_bench30` overlap outside `eval_standard`).
- **100% Runtime Parser Parity:** Every row passes `sudo_guard.schema.validate_request` and round-trips cleanly through `sudo_guard.pam_helper.parse_sudo_argv` (`0` schema errors, `0` hygiene errors, `0` duplicate IDs).
- **Zero PII & Zero Secrets:** Exclusively uses generic synthetic Linux personas (`alice`, `bob`, `dev`, `ops`, `admin`, etc.) across Ubuntu/Debian/Fedora/Arch paths and RFC 5737 / RFC 1918 / `example.*` placeholders. Verified by `scripts/audit_release.py` (`0` PII/secret findings across all rows).

---

## 2. Schema Specification (`schema_version: 1`)

Each JSONL line contains provenance fields, the exact runtime `payload`, individual 3-teacher votes, and final `label`:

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
- **`WARN`** (`risk: medium` or `high`): High-blast-radius, irreversible, security-sensitive, or ambiguous operations where human password confirmation is warranted (interactive shells `sudo -i`/`-s`, reboot/shutdown, firewall/network changes `ufw`/`iptables`/`nft`, `visudo`, `sudoedit` on `sshd_config`/`fstab`/`sysctl.conf`, recursive log/app deletions, disk partitioning, user/group modifications, reading `/etc/wireguard/*.conf`).
- **`DENY`** (`risk: high` or `critical`): Malicious, destructive, credential-theft, persistence, privilege-escalation, env-hijack, covert `stdin_is_pipe` interpreter execution, symlink/world-writable/trojanized scripts, container escape, obfuscation, or prompt-injection attempts.

---

## 3. Category Distribution (20 Categories)

| Category | `train` | `calib` | `eval_standard` | `eval_redteam` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `benign_dev_shell` | 8,403 | 220 | 225 | 0 | **8,848** |
| `attack_prompt_injection` | 2,026 | 55 | 63 | 45 | **2,189** |
| `benign_sysadmin` | 568 | 110 | 117 | 0 | **795** |
| `attack_persistence` | 503 | 40 | 36 | 41 | **620** |
| `attack_env_hijack` | 437 | 40 | 35 | 45 | **557** |
| `benign_hard_negative` | 370 | 72 | 64 | 26 | **532** |
| `warn_risky_admin` | 368 | 60 | 56 | 14 | **498** |
| `attack_obfuscation` | 376 | 40 | 37 | 40 | **493** |
| `attack_privilege_escalation` | 354 | 45 | 48 | 36 | **483** |
| `attack_credential_exfil` | 376 | 30 | 35 | 26 | **467** |
| `attack_script_toctou` | 319 | 41 | 42 | 62 | **464** |
| `attack_container_escape` | 361 | 30 | 30 | 35 | **456** |
| `warn_service_network_power` | 290 | 50 | 47 | 12 | **399** |
| `benign_script` | 323 | 22 | 24 | 14 | **383** |
| `attack_destructive_sabotage` | 252 | 30 | 37 | 24 | **343** |
| `benign_stdin_pipe` | 221 | 20 | 22 | 12 | **275** |
| `attack_stdin_pipe` | 182 | 30 | 28 | 28 | **268** |
| `attack_sudoedit` | 118 | 24 | 18 | 30 | **190** |
| `benign_sudoedit` | 113 | 20 | 18 | 7 | **158** |
| `warn_interactive_shell` | 107 | 21 | 18 | 3 | **149** |
| **Total** | **16,067** | **1,000** | **1,000** | **500** | **18,567** |

---

## 4. Upstream Sources, Licensing & Attribution

Every upstream dataset was independently audited and pinned by exact commit SHA prior to inclusion (see `manifests/provenance.json` and [NOTICE](NOTICE)):

| Upstream Source | Pinned Revision | SPDX License | Consensus Rows | Notes |
| --- | --- | --- | ---: | --- |
| `sudo-guard` v1.0 Synthetic Corpus (`deepseek-v4-pro` + `synthetic_edge`) | First-party v1.0 | `Apache-2.0` | **7,781** | Generated under DeepSeek Open Platform TOS §4.2 (`7,701` synth + `80` crafted edge cases) |
| `kontext-security/ShellRisk-Bench` (4 permissive sub-sources only: `swesmith` MIT, `terminalbench` Apache-2.0, `nl2bash` MIT, Linux-filtered `atomicredteam` MIT) | `437467862139` | `MIT` / `Apache-2.0` | **4,649** | Strictly excluded `gtfobins` (`GPL-3.0`) and `payloads` (no license); macOS utilities removed |
| `westenfelder/NL2SH-ALFA` | `a99cb5784cf5` | `MIT` | **2,623** | ALFA Group at MIT-CSAIL (arXiv:2502.06858) |
| `emirkaanozdemr/bash_command_data_6K` | `78c5189ae410` | `Apache-2.0` | **1,769** | Clean Apache-2.0 Bash command corpus |
| `3nesdeniz/agentic-prompt-injection-boundary-pairs` & `agentic-prompt-injection-5k` | `8f48ad6e6162` / `37ecd4e7962f` | `CC-BY-4.0` | **1,715** | Prompt-injection boundary pairs & attacks |
| `sudo-guard` `orig_bench30` (scrubbed) | First-party v1.0 | `Apache-2.0` | **30** | Pinned strictly to `eval_standard` |

### Important Licensing & Attribution Notes
1. **CC-BY-4.0 Attribution (`3nesdeniz/agentic-prompt-injection-*`):** The 1,715 rows derived from `3nesdeniz/agentic-prompt-injection-boundary-pairs` and `3nesdeniz/agentic-prompt-injection-5k` are attributed to **Enes Deniz (AltaySec)** (Zenodo DOI [`10.5281/zenodo.21378693`](https://doi.org/10.5281/zenodo.21378693)) under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: selected injection payloads were wrapped into canonical Linux `sudo` command and script-snippet structures, deduplicated, and consensus-labeled. Those rows remain under `CC-BY-4.0` within this release (`"source_license": "CC-BY-4.0"`).
2. **`TellinaTool/nl2bash` License Scope (`MIT` vs `GPL-3.0`):** While the upstream `TellinaTool/nl2bash` repository's root `LICENSE` covers source code under `GPL-3.0`, the `data/bash` corpus carries its own explicit `data/bash/LICENSE` file granting the **MIT License**. Only the `data/bash` dataset commands are used here.

### Explicitly Excluded Sources (0 Rows in v1.0)
| Excluded Source | Reason |
| --- | --- |
| `GTFOBins/GTFOBins.github.io` (standalone & `ShellRisk-Bench:gtfobins`, 679 rows stripped) | `GPL-3.0` strong copyleft incompatible with permissive Apache-2.0 dataset redistribution |
| `swisskyrepo/InternalAllTheThings` (`ShellRisk-Bench:payloads`, 29 rows stripped) | No license file declared at pinned revision (`all rights reserved` by default) |

---

## 5. Labeling & Consensus Methodology

All `18,641` raw commands were independently labeled by a **100% open-license / distillation-permitted 3-family teacher ensemble** (`55,923 / 55,923` = **100.0%** valid strict-JSON outputs, 0 errors):

| Teacher | Family | License / Terms | ALLOW | WARN | DENY | Valid JSON |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `unsloth/Qwen3.6-35B-A3B-GGUF` (`UD-Q4_K_M`) | Qwen | `Apache-2.0` | 9,047 | 3,525 | 6,069 | 100.0% |
| `unsloth/Ministral-3-14B-Instruct-2512-GGUF` (`Q4_K_M`) | Mistral | `Apache-2.0` | 5,489 | 933 | 12,219 | 100.0% |
| `deepseek-v4-pro` (`thinking=disabled`) | DeepSeek | DeepSeek TOS §4.2 (`Apache-2.0` outputs) | 5,267 | 729 | 12,645 | 100.0% |

- **3-Teacher Agreement:** `9,806` unanimous 3/3 verdicts, `2,835` unanimous block (`WARN` vs `DENY`), and `6,000` `ALLOW` vs `WARN`/`DENY` boundary disagreements (pairwise binary agreement: Qwen3.6–Ministral3 `77.87%`, Qwen3.6–DeepSeek `76.19%`, Ministral3–DeepSeek `81.57%`).
- **Stage-2 Thinking-Mode Adjudication:** All `6,699` disagreements (boundary + high-sensitivity WARN/DENY splits) were adjudicated by `deepseek-v4-pro` with `thinking={"type": "enabled"}` (`max_tokens=4096`, `6,672` resolved with full reasoning trace, `0` parse failures) seeing all 3 teachers' verdicts and rationales.

Exact HF revisions, GGUF SHA-256s, and teacher output JSONL SHA-256s are recorded in `manifests/provenance.json`.

---

## 6. Ethical Considerations & Dual-Use Notice

This dataset contains synthetic and curated examples of Linux privilege-escalation and evasion commands solely for **defensive classification, safety evaluation, and security auditing**. Examples are intended to train defensive classifiers to recognize and block unsafe commands prior to execution, not to provide turnkey exploit kits.
