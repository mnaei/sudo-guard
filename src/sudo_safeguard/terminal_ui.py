"""Minimalist, zero-dependency responsive terminal layout helpers for sudo-safeguard.

Shared by both the root-executed PAM TTY banner and `sudo-safeguard-ctl` so output
adapts cleanly to any terminal width (narrow split panes, standard 80-col, ultra-wide
monitors, or piped stdout) without third-party dependencies.
"""

from __future__ import annotations

import locale
import os
import re
import shutil
import unicodedata
from typing import Any

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

# Minimal SGR styling palette (basic 16-color, widely supported across Linux/SSH terminals)
SGR_RESET = "\033[0m"
SGR_BOLD = "\033[1m"
SGR_DIM = "\033[2m"
SGR_RED = "\033[31m"
SGR_GREEN = "\033[32m"
SGR_YELLOW = "\033[33m"
SGR_BOLD_RED = "\033[1;31m"
SGR_BOLD_GREEN = "\033[1;32m"
SGR_BOLD_YELLOW = "\033[1;33m"

VERDICT_SGR: dict[str, str] = {
    "ALLOW": SGR_GREEN,
    "WARN": SGR_YELLOW,
    "DENY": SGR_RED,
}
VERDICT_BOLD_SGR: dict[str, str] = {
    "ALLOW": SGR_BOLD_GREEN,
    "WARN": SGR_BOLD_YELLOW,
    "DENY": SGR_BOLD_RED,
}

# Responsive layout breakpoint (columns)
WIDE_BREAKPOINT = 76
DEFAULT_MAX_WIDTH = 104
MIN_WIDTH = 36


def char_width(ch: str) -> int:
    """Return terminal display column width for a single Unicode character."""
    if not ch:
        return 0
    if unicodedata.combining(ch):
        return 0
    cat = unicodedata.category(ch)
    if cat in {"Cc", "Cf", "Mn", "Me"}:
        return 0
    if unicodedata.east_asian_width(ch) in {"F", "W"}:
        return 2
    return 1


def display_width(text: str) -> int:
    """Return visible terminal column width of text, ignoring ANSI CSI escape sequences."""
    plain = _ANSI_CSI_RE.sub("", text)
    return sum(char_width(ch) for ch in plain)


def supports_color(*, fd: int | None = None, stream: Any = None) -> bool:
    """Return True when basic ANSI color output is appropriate for the target terminal."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return False
    if fd is not None:
        try:
            return os.isatty(fd)
        except OSError:
            return False
    if stream is not None and hasattr(stream, "isatty"):
        try:
            return bool(stream.isatty())
        except OSError:
            return False
    return False


def supports_unicode(*, stream: Any = None) -> bool:
    """Return True when the active stream/locale supports UTF-8 box-drawing glyphs."""
    enc = getattr(stream, "encoding", None) or locale.getpreferredencoding(False) or "utf-8"
    return "utf" in str(enc).lower()


def to_ascii_safe(text: str) -> str:
    """Degrade common Unicode punctuation cleanly to pure ASCII for non-UTF-8 locales."""
    replaced = (
        text.replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2022", "*")
        .replace("\u00b7", "/")
        .replace("\u2026", "...")
    )
    return replaced.encode("ascii", errors="replace").decode("ascii")


def get_terminal_width(
    *,
    fd: int | None = None,
    default: int = 80,
    min_width: int = MIN_WIDTH,
    max_width: int | None = DEFAULT_MAX_WIDTH,
) -> int:
    """Detect terminal width from a TTY fd, $COLUMNS, or stdout, safely clamped."""
    cols: int | None = None
    if fd is not None:
        try:
            size = os.get_terminal_size(fd)
            if size.columns > 0:
                cols = size.columns
        except OSError:
            pass

    if cols is None:
        env_cols = os.environ.get("COLUMNS", "").strip()
        if env_cols.isdigit() and int(env_cols) > 0:
            cols = int(env_cols)

    if cols is None:
        try:
            cols = shutil.get_terminal_size(fallback=(default, 24)).columns
        except OSError:
            cols = default

    if cols <= 0:
        cols = default
    cols = max(min_width, cols)
    if max_width is not None:
        cols = min(cols, max_width)
    return cols


def style(text: str, code: str, *, use_color: bool) -> str:
    """Wrap text in a single ANSI SGR style code when color is enabled."""
    if not use_color or not code or not text:
        return text
    return f"{code}{text}{SGR_RESET}"


def _slice_token(token: str, width: int) -> list[str]:
    """Hard-split an overlong single token strictly by terminal display columns."""
    limit = max(1, width)
    chunks: list[str] = []
    buf: list[str] = []
    cur_w = 0
    for ch in token:
        cw = char_width(ch)
        if buf and cur_w + cw > limit:
            chunks.append("".join(buf))
            buf = [ch]
            cur_w = cw
        else:
            buf.append(ch)
            cur_w += cw
    if buf:
        chunks.append("".join(buf))
    return chunks or [""]


def wrap_text(text: str, width: int) -> list[str]:
    """Word-wrap plain text by true terminal cell width without breaking hyphens unnecessarily."""
    limit = max(8, width)
    words = text.split()
    if not words:
        return [""]

    lines: list[str] = []
    current = ""
    current_w = 0

    for word in words:
        ww = display_width(word)
        if not current:
            if ww <= limit:
                current = word
                current_w = ww
            else:
                parts = _slice_token(word, limit)
                lines.extend(parts[:-1])
                current = parts[-1]
                current_w = display_width(current)
            continue

        if current_w + 1 + ww <= limit:
            current = f"{current} {word}"
            current_w += 1 + ww
        else:
            lines.append(current)
            if ww <= limit:
                current = word
                current_w = ww
            else:
                parts = _slice_token(word, limit)
                lines.extend(parts[:-1])
                current = parts[-1]
                current_w = display_width(current)

    if current:
        lines.append(current)
    return lines


def wrap_delimited(
    items: list[str],
    sep: str,
    width: int,
    *,
    trailing_sep: bool = False,
) -> list[str]:
    """Pack logical items separated by `sep` onto lines `<= width`, breaking cleanly at separators."""
    limit = max(8, width)
    cleaned = [item.strip() for item in items if item and item.strip()]
    if not cleaned:
        return [""]

    sep_w = display_width(sep)
    trail = sep.rstrip() if trailing_sep else ""
    trail_w = display_width(trail)

    lines: list[str] = []
    current = ""
    current_w = 0

    for idx, item in enumerate(cleaned):
        is_last = idx == len(cleaned) - 1
        need_trail = (not is_last) and bool(trail)
        reserve = trail_w if need_trail else 0
        iw = display_width(item)

        if not current:
            if iw + reserve <= limit:
                current = item
                current_w = iw
            else:
                wrapped = wrap_text(item, max(8, limit - reserve))
                lines.extend(wrapped[:-1])
                current = wrapped[-1]
                current_w = display_width(current)
            continue

        if current_w + sep_w + iw + reserve <= limit:
            current = f"{current}{sep}{item}"
            current_w += sep_w + iw
        else:
            lines.append(f"{current}{trail}" if trail else current)
            if iw + reserve <= limit:
                current = item
                current_w = iw
            else:
                wrapped = wrap_text(item, max(8, limit - reserve))
                lines.extend(wrapped[:-1])
                current = wrapped[-1]
                current_w = display_width(current)

    if current:
        lines.append(current)
    return lines


def format_kv_lines(
    label: str,
    value_lines: list[str],
    *,
    width: int,
    indent: str = "",
    label_col: int = 13,
    stacked: bool = False,
    use_color: bool = False,
    value_sgr: str = "",
    bullet: str = "",
    continuation_prefix: str = "",
) -> list[str]:
    """Render a label + pre-wrapped value lines in either side-by-side or stacked layout."""
    styled_label = style(label, SGR_DIM, use_color=use_color)
    lines = value_lines or [""]

    if stacked:
        out: list[str] = []
        if label:
            out.append(f"{indent}{styled_label}")
        val_indent = f"{indent}  "
        cont_indent = val_indent + (" " * display_width(bullet)) + continuation_prefix
        for idx, line in enumerate(lines):
            pfx = f"{val_indent}{bullet}" if idx == 0 else cont_indent
            out.append(f"{pfx}{style(line, value_sgr, use_color=use_color)}")
        return out

    # Side-by-side layout with hanging indent
    pad_n = max(1, label_col - display_width(label))
    first_pad = " " * pad_n
    hang_pad = " " * (max(label_col, display_width(label) + 1) + display_width(bullet))
    if continuation_prefix:
        hang_pad = hang_pad + continuation_prefix

    out = []
    for idx, line in enumerate(lines):
        if idx == 0:
            if label:
                out.append(
                    f"{indent}{styled_label}{first_pad}{bullet}"
                    f"{style(line, value_sgr, use_color=use_color)}"
                )
            else:
                out.append(
                    f"{indent}{' ' * label_col}{bullet}"
                    f"{style(line, value_sgr, use_color=use_color)}"
                )
        else:
            out.append(f"{indent}{hang_pad}{style(line, value_sgr, use_color=use_color)}")
    return out
