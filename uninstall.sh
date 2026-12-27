#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run uninstall.sh as root (e.g. sudo ./uninstall.sh)" >&2
  exit 1
fi

PAM_FILE="/etc/pam.d/sudo"
PAM_BACKUP="/etc/pam.d/sudo.pre-sudo-safeguard.bak"

# 1. Restore /etc/pam.d/sudo first (so sudo password auth is always intact)
if [ -f "$PAM_BACKUP" ]; then
  cp -a "$PAM_BACKUP" "$PAM_FILE"
  rm -f "$PAM_BACKUP"
elif [ -f "$PAM_FILE" ] && grep -Fq "pam_sudo_safeguard_helper.py" "$PAM_FILE"; then
  PAM_TMP="$(mktemp)"
  grep -Fv "pam_sudo_safeguard_helper.py" "$PAM_FILE" > "$PAM_TMP"
  install -m 0644 -o root -g root "$PAM_TMP" "$PAM_FILE"
  rm -f "$PAM_TMP"
fi

# 2. Remove sudoers drop-in
rm -f /etc/sudoers.d/90-sudo-safeguard

# 3. Stop and disable systemd service
if command -v systemctl >/dev/null 2>&1; then
  systemctl disable --now sudo-safeguard.service 2>/dev/null || true
  rm -f /etc/systemd/system/sudo-safeguard.service
  systemctl daemon-reload
fi

# 4. Remove installed runtime/CLI (preserve /var/log/sudo-safeguard for audit history)
rm -rf /opt/sudo-safeguard
rm -f /usr/local/bin/sudo-safeguard-ctl

echo "sudo-safeguard uninstalled. Audit logs preserved in /var/log/sudo-safeguard/."
