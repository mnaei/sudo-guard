#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: sudo ./install.sh [OPTIONS]

Install sudo-safeguard v0.1.2 as an isolated systemd service + PAM auth gate.

Environment variables / options:
  LLAMA_SRC       Directory containing CPU-capable llama-server (auto-detected if unset)
  SYS1_SRC        Directory containing ModernBERT ONNX files (model.onnx, tokenizer.json, calibration.json)
  MODEL_SRC       Path to System 2 GGUF model file
  MANIFEST_SRC    Path to artifacts.sha256 checksum manifest
  PYTHON_BIN      System python3 binary (outside /home, default: /usr/bin/python3)
  UV_BIN          Optional uv binary for faster venv setup

Options:
  --generate-manifest  Generate /opt/sudo-safeguard/models/artifacts.sha256 from installed model files
                       when MANIFEST_SRC is not provided (for custom local builds only).
  --skip-pam           Install daemon/CLI/service without patching /etc/pam.d/sudo or sudoers.
  -h, --help           Show this help message.
EOF
}

GENERATE_MANIFEST=0
SKIP_PAM=0

while [ $# -gt 0 ]; do
  case "$1" in
    --generate-manifest) GENERATE_MANIFEST=1; shift ;;
    --skip-pam) SKIP_PAM=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$(id -u)" -ne 0 ]; then
  echo "Run install.sh as root (e.g. sudo ./install.sh)" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
DEST="/opt/sudo-safeguard"
PAM_FILE="/etc/pam.d/sudo"
PAM_BACKUP="/etc/pam.d/sudo.pre-sudo-safeguard.bak"
PAM_HELPER="$DEST/pam_sudo_safeguard_helper.py"
PAM_LINE="auth       sufficient pam_exec.so quiet $PAM_HELPER"

# Auto-detect system python3 outside /home and /root (ProtectHome=yes in systemd unit)
detect_python() {
  if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
    echo "$PYTHON_BIN"
    return 0
  fi
  for cand in /usr/bin/python3 /usr/local/bin/python3 "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      real="$(readlink -f "$cand" 2>/dev/null || echo "$cand")"
      case "$real" in
        /home/*|/root/*) continue ;;
      esac
      echo "$cand"
      return 0
    fi
  done
  echo "No system python3 found outside /home; set PYTHON_BIN explicitly." >&2
  return 1
}

detect_llama_dir() {
  if [ -n "${LLAMA_SRC:-}" ]; then
    echo "$LLAMA_SRC"
    return 0
  fi
  if found="$(command -v llama-server 2>/dev/null || true)" && [ -n "$found" ]; then
    dirname "$(readlink -f "$found")"
    return 0
  fi
  for cand in /usr/local/bin/llama-server /usr/bin/llama-server /opt/llama.cpp/bin/llama-server; do
    if [ -x "$cand" ]; then
      dirname "$(readlink -f "$cand")"
      return 0
    fi
  done
  return 1
}

SYSTEM_PYTHON="$(detect_python)"
UV_BIN="${UV_BIN:-$(command -v uv 2>/dev/null || true)}"

LLAMA_DIR="$(detect_llama_dir || true)"
SYS1_SRC="${SYS1_SRC:-$REPO_DIR/models/modernbert}"
if [ -z "${MODEL_SRC:-}" ]; then
  if [ -f "$REPO_DIR/models/qwen08b-sudo-guard-v1.1-q8_0.gguf" ]; then
    MODEL_SRC="$REPO_DIR/models/qwen08b-sudo-guard-v1.1-q8_0.gguf"
  else
    MODEL_SRC="$REPO_DIR/models/qwen08b-sudo-guard-v1-q8_0.gguf"
  fi
fi
if [ -z "${MANIFEST_SRC:-}" ]; then
  if [ -f "$REPO_DIR/manifests/runtime-v0.1.1.sha256" ]; then
    MANIFEST_SRC="$REPO_DIR/manifests/runtime-v0.1.1.sha256"
  else
    MANIFEST_SRC="$REPO_DIR/manifests/artifacts.sha256"
  fi
fi

if [ -z "$LLAMA_DIR" ] || [ ! -x "$LLAMA_DIR/llama-server" ]; then
  echo "llama-server not found. Install llama.cpp or set LLAMA_SRC=/path/to/llama/dir." >&2
  exit 1
fi

if [ ! -f "$MODEL_SRC" ]; then
  echo "System 2 GGUF model not found at $MODEL_SRC (set MODEL_SRC=...)." >&2
  exit 1
fi

for req_file in model.onnx tokenizer.json calibration.json; do
  if [ ! -f "$SYS1_SRC/$req_file" ]; then
    echo "System 1 file not found: $SYS1_SRC/$req_file (set SYS1_SRC=...)." >&2
    exit 1
  fi
done

if [ ! -f "$MANIFEST_SRC" ] && [ "$GENERATE_MANIFEST" -ne 1 ]; then
  echo "Checksum manifest not found at $MANIFEST_SRC." >&2
  echo "Provide MANIFEST_SRC=... or pass --generate-manifest for custom local weights." >&2
  exit 1
fi

# 1. Create dedicated unprivileged system user & group
if ! id -u sudo-safeguard >/dev/null 2>&1; then
  NOLOGIN="/usr/sbin/nologin"
  [ -x "$NOLOGIN" ] || NOLOGIN="/sbin/nologin"
  [ -x "$NOLOGIN" ] || NOLOGIN="/bin/false"
  useradd --system --no-create-home --shell "$NOLOGIN" --user-group sudo-safeguard
fi

# 2. Install isolated CPU-only llama-server binaries (omit GPU libs so GPUs are never touched)
install -d -m 0755 -o root -g root "$DEST" "$DEST/bin" "$DEST/models" "$DEST/models/modernbert"
LLAMA_DIR_REAL="$(readlink -f "$LLAMA_DIR")"
DEST_BIN_REAL="$(readlink -f "$DEST/bin")"
if [ "$LLAMA_DIR_REAL" != "$DEST_BIN_REAL" ]; then
  install -m 0755 -o root -g root "$LLAMA_DIR/llama-server" "$DEST/bin/llama-server"
  for lib in "$LLAMA_DIR"/libllama*.so* "$LLAMA_DIR"/libmtmd*.so* "$LLAMA_DIR"/libggml.so* "$LLAMA_DIR"/libggml-base.so* "$LLAMA_DIR"/libggml-cpu*.so*; do
    [ -e "$lib" ] || continue
    cp -a "$lib" "$DEST/bin/"
  done
fi
chown -R root:root "$DEST/bin"
chmod 0755 "$DEST/bin"

# 3. Build root-owned isolated Python venv using system python3 + install sudo-safeguard package
if [ ! -x "$DEST/.venv/bin/python" ]; then
  if [ -n "$UV_BIN" ] && [ -x "$UV_BIN" ]; then
    "$UV_BIN" venv --python "$SYSTEM_PYTHON" "$DEST/.venv"
  else
    "$SYSTEM_PYTHON" -m venv "$DEST/.venv"
  fi
fi

if [ -n "$UV_BIN" ] && [ -x "$UV_BIN" ]; then
  "$UV_BIN" pip install --python "$DEST/.venv/bin/python" --upgrade \
    onnxruntime "tokenizers==0.21.4" numpy "tree-sitter>=0.23.0" "tree-sitter-bash>=0.23.0"
  "$UV_BIN" pip install --python "$DEST/.venv/bin/python" --no-deps --reinstall "$REPO_DIR"
else
  "$DEST/.venv/bin/pip" install --no-cache-dir --upgrade \
    onnxruntime "tokenizers==0.21.4" numpy "tree-sitter>=0.23.0" "tree-sitter-bash>=0.23.0"
  "$DEST/.venv/bin/pip" install --no-cache-dir --no-deps --force-reinstall "$REPO_DIR"
fi
chown -R root:root "$DEST/.venv"
chmod -R a+rX "$DEST/.venv"

# 4. Install System 1 (ModernBERT ONNX) and System 2 (GGUF) models (read-only for sudo-safeguard)
for f in model.onnx model.int8.onnx tokenizer.json calibration.json tokenizer_config.json config.json; do
  if [ -f "$SYS1_SRC/$f" ]; then
    install -m 0640 -o root -g sudo-safeguard "$SYS1_SRC/$f" "$DEST/models/modernbert/$f"
  fi
done
MODEL_BASENAME="$(basename "$MODEL_SRC")"
install -m 0640 -o root -g sudo-safeguard "$MODEL_SRC" "$DEST/models/$MODEL_BASENAME"

# Install or generate SHA-256 checksum manifest for fail-closed startup verification
if [ -f "$MANIFEST_SRC" ]; then
  install -m 0640 -o root -g sudo-safeguard "$MANIFEST_SRC" "$DEST/models/artifacts.sha256"
else
  (
    cd "$DEST/models"
    SUM_FILES=(
      "modernbert/model.onnx"
      "modernbert/tokenizer.json"
      "modernbert/calibration.json"
      "$MODEL_BASENAME"
    )
    if [ -f "modernbert/model.int8.onnx" ]; then
      SUM_FILES+=("modernbert/model.int8.onnx")
    fi
    sha256sum "${SUM_FILES[@]}" > "$DEST/models/artifacts.sha256"
  )
  chown root:sudo-safeguard "$DEST/models/artifacts.sha256"
  chmod 0640 "$DEST/models/artifacts.sha256"
  echo "Generated local artifact checksum manifest at $DEST/models/artifacts.sha256:"
  cat "$DEST/models/artifacts.sha256"
fi

# 5. Install thin root-owned entrypoints (PAM helper and CLI)
cat > "$PAM_HELPER" <<'EOF'
#!/opt/sudo-safeguard/.venv/bin/python
from sudo_safeguard.pam_helper import main
raise SystemExit(main())
EOF
chown root:root "$PAM_HELPER"
chmod 0755 "$PAM_HELPER"

cat > /usr/local/bin/sudo-safeguard-ctl <<'EOF'
#!/opt/sudo-safeguard/.venv/bin/python
from sudo_safeguard.cli import main
raise SystemExit(main())
EOF
chown root:root /usr/local/bin/sudo-safeguard-ctl
chmod 0755 /usr/local/bin/sudo-safeguard-ctl

# 6. Install policy.example.json ONLY if policy.json does not already exist (never clobber user config)
if [ ! -f "$DEST/policy.json" ]; then
  install -m 0640 -o root -g sudo-safeguard "$REPO_DIR/policy.example.json" "$DEST/policy.json"
  echo "Installed default policy to $DEST/policy.json — review allow_users/allow_groups before enabling."
else
  echo "Preserving existing $DEST/policy.json."
fi

# Validate policy and artifact SHA-256 manifest before starting daemon
/usr/local/bin/sudo-safeguard-ctl check-config --policy "$DEST/policy.json" --verify-artifacts

# 7. Audit log directory: writable by sudo-safeguard, readable by admin group, immutable to regular users
LOG_GROUP="root"
if getent group adm >/dev/null 2>&1; then
  LOG_GROUP="adm"
elif getent group wheel >/dev/null 2>&1; then
  LOG_GROUP="wheel"
fi
install -d -m 2750 -o sudo-safeguard -g "$LOG_GROUP" /var/log/sudo-safeguard
if [ ! -f /var/log/sudo-safeguard/decisions.jsonl ]; then
  touch /var/log/sudo-safeguard/decisions.jsonl
fi
chown sudo-safeguard:"$LOG_GROUP" /var/log/sudo-safeguard/decisions.jsonl
chmod 0640 /var/log/sudo-safeguard/decisions.jsonl

# 8. Install & restart hardened systemd service
install -m 0644 -o root -g root "$REPO_DIR/sudo-safeguard.service" /etc/systemd/system/sudo-safeguard.service
systemctl daemon-reload
systemctl enable sudo-safeguard.service
systemctl restart sudo-safeguard.service

echo "Waiting for sudo-safeguard daemon to verify artifacts, load models, and open socket..."
for _ in $(seq 1 120); do
  if [ -S /run/sudo-safeguard/safeguard.sock ]; then
    break
  fi
  if ! systemctl is-active --quiet sudo-safeguard.service; then
    echo "sudo-safeguard.service failed to start! Check: journalctl -u sudo-safeguard.service -n 50" >&2
    exit 1
  fi
  sleep 1
done

if [ ! -S /run/sudo-safeguard/safeguard.sock ]; then
  echo "Timed out waiting for /run/sudo-safeguard/safeguard.sock" >&2
  exit 1
fi

if [ "$SKIP_PAM" -eq 1 ]; then
  echo "sudo-safeguard daemon installed and active (--skip-pam specified; PAM/sudoers untouched)."
  exit 0
fi

# 9. Ensure every sudo command is evaluated (compatible with both sudo-rs and classic sudo.ws)
VISUDO_BIN="$(command -v visudo 2>/dev/null || echo /usr/sbin/visudo)"
SUDOERS_TMP="$(mktemp)"
trap 'rm -f "$SUDOERS_TMP"' EXIT
cat > "$SUDOERS_TMP" <<'EOF'
# Managed by sudo-safeguard: evaluate every sudo invocation instead of reusing cached tickets.
Defaults timestamp_timeout=0
EOF
"$VISUDO_BIN" -cf "$SUDOERS_TMP"
install -m 0440 -o root -g root "$SUDOERS_TMP" /etc/sudoers.d/90-sudo-safeguard

# 10. Hook /etc/pam.d/sudo across distros (Debian/Ubuntu, Fedora/RHEL, Arch/SUSE)
if [ ! -f "$PAM_FILE" ]; then
  echo "PAM config not found at $PAM_FILE; skipping PAM integration." >&2
  exit 1
fi

if [ ! -f "$PAM_BACKUP" ]; then
  cp -a "$PAM_FILE" "$PAM_BACKUP"
fi

if ! grep -Fq "pam_sudo_safeguard_helper.py" "$PAM_FILE"; then
  PAM_TMP="$(mktemp)"
  if grep -Eq '^@include[[:space:]]+common-auth' "$PAM_FILE"; then
    # Debian / Ubuntu
    awk -v line="$PAM_LINE" '
      !done && /^@include[[:space:]]+common-auth/ { print line; done=1 }
      { print }
    ' "$PAM_FILE" > "$PAM_TMP"
  elif grep -Eq '^auth[[:space:]]+(include|substack)[[:space:]]+(system-auth|password-auth)' "$PAM_FILE"; then
    # Fedora / RHEL / CentOS / Rocky / Arch
    awk -v line="$PAM_LINE" '
      !done && /^auth[[:space:]]+(include|substack)[[:space:]]+(system-auth|password-auth)/ { print line; done=1 }
      { print }
    ' "$PAM_FILE" > "$PAM_TMP"
  else
    # Generic Linux fallback: insert before first auth rule
    awk -v line="$PAM_LINE" '
      !done && /^auth[[:space:]]/ { print line; done=1 }
      { print }
    ' "$PAM_FILE" > "$PAM_TMP"
  fi

  if ! grep -Fq "pam_sudo_safeguard_helper.py" "$PAM_TMP"; then
    echo "Failed to patch $PAM_FILE safely; leaving original PAM config intact." >&2
    rm -f "$PAM_TMP"
    exit 1
  fi
  install -m 0644 -o root -g root "$PAM_TMP" "$PAM_FILE"
  rm -f "$PAM_TMP"
fi

echo "sudo-safeguard v0.1.2 installed and active!"
systemctl status --no-pager -n 10 sudo-safeguard.service
