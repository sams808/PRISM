"""
make_user_guide.py — regenerate docs/USER_GUIDE.md from qt_help.py.

qt_help.py (the in-app F1 guide, the module guides and the About dialog) is
the single source of the user documentation; this script converts its
restricted HTML subset to markdown so the repo copy can never drift from
what the app shows.

Supported HTML: h1/h2/h3, p, ul/ol/li (not nested), b, i, code, br, sup,
a href, and any HTML entity.

Run from the repo root after editing core/qt_help.py:
    python tools/make_user_guide.py
"""
from __future__ import annotations

import html
import re

ENTITIES = {
    "&mdash;": "—", "&ndash;": "–", "&amp;": "&", "&nbsp;": " ",
    "&middot;": "·", "&rarr;": "→", "&larr;": "←", "&asymp;": "≈",
    "&sup2;": "²", "&theta;": "θ", "&lambda;": "λ", "&mu;": "μ",
    "&Delta;": "Δ", "&delta;": "δ", "&eta;": "η", "&sigma;": "σ",
    "&Aring;": "Å", "&deg;": "°", "&plusmn;": "±", "&times;": "×",
    "&gt;": ">", "&lt;": "<", "&#39;": "'", "&quot;": '"',
    "&rsaquo;": "›", "&lsaquo;": "‹", "&hellip;": "…",
}


def _number_ordered_lists(s: str) -> str:
    """<ol><li>…</li></ol> → '1. …' items (lists are never nested here)."""
    def one_list(m: re.Match) -> str:
        n = [0]

        def item(_m: re.Match) -> str:
            n[0] += 1
            return f"\n{n[0]}. "
        return "\n" + re.sub(r"<li[^>]*>\s*", item, m.group(1)) + "\n"
    return re.sub(r"<ol[^>]*>(.*?)</ol>", one_list, s, flags=re.S)


def html_to_md(src: str, shift: int = 0) -> str:
    """Convert the help HTML subset to markdown; `shift` demotes every
    heading by that many levels (module guides sit under one h1)."""
    s = src
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<div[^>]*>|</div>", "", s)
    for level in (1, 2, 3):
        s = re.sub(rf"<h{level}[^>]*>\s*", "\n" + "#" * (level + shift) + " ", s)
    s = re.sub(r"\s*</h[123]>", "\n", s)
    s = _number_ordered_lists(s)
    s = re.sub(r"<ul[^>]*>", "\n", s)
    s = re.sub(r"</ul>", "\n", s)
    s = re.sub(r"<li[^>]*>\s*", "\n- ", s)
    s = re.sub(r"\s*</li>", "", s)
    s = re.sub(r"<p[^>]*>\s*", "\n", s)
    s = re.sub(r"\s*</p>", "\n", s)
    s = re.sub(r"<br\s*/?>\s*", "  \n", s)
    s = re.sub(r'<a\s+href="([^"]+)"[^>]*>(.*?)</a>', r"[\2](\1)", s, flags=re.S)
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s)
    s = re.sub(r"</?b>", "**", s)
    s = re.sub(r"</?i>", "*", s)
    s = re.sub(r"</?code>", "`", s)
    s = re.sub(r"<[^>]+>", "", s)  # anything left (spans, style carriers)
    for ent, ch in ENTITIES.items():
        s = s.replace(ent, ch)
    s = html.unescape(s)  # every remaining entity (&harr;, &#8315;, …)
    # collapse intra-paragraph hard wraps the HTML never rendered
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + "\n"


def main() -> None:
    import os
    import sys
    # this file lives in tools/, so add repo root to sys.path to import core.qt_help
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import core.qt_help as qt_help

    parts = [
        "<!-- Generated from qt_help.py by make_user_guide.py. Edit qt_help.py, then regenerate. -->\n",
        html_to_md(qt_help.HELP_HTML),
        "\n---\n",
        "# Module guides\n\nThe same guides open in the app under Help › Module guides.\n",
    ]
    for body in qt_help.MODULE_GUIDES.values():
        parts.append(html_to_md(body, shift=1))
    parts += ["\n---\n", html_to_md(qt_help.ABOUT_HTML)]
    out = "\n".join(parts)
    path = os.path.join(repo_root, "docs", "USER_GUIDE.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print(f"{path} regenerated ({len(out.splitlines())} lines).")


if __name__ == "__main__":
    main()
