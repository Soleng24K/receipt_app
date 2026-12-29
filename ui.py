"""Shared look for every page: theme CSS, sidebar and small HTML pieces.

UI only. The checking logic lives in core/.
"""

from __future__ import annotations

import html
import re

import streamlit as st

# Field names inside a sentence ("The amount looks edited").
FIELD_IN_SENTENCE = {
    "amount": "amount",
    "amount2": "second amount",
    "debit": "debit amount",
    "name_top": "name at the top",
    "trx_id": "transaction ID",
    "id2": "second ID",
    "date": "date and time",
    "sender": "sender's name",
    "from_account": "sender's account number",
    "receiver": "receiver's name",
    "to_account": "receiver's account number",
    "bank": "bank name",
    "merchant_id": "merchant ID",
    "external_id": "external ID",
    "hash": "transaction hash",
    "fee": "fee",
    "total": "total",
    "exchange_rate": "exchange rate",
    "outlet": "outlet",
    "remark": "remark",
    "apv": "approval code",
    "purchase": "purchase number",
    "trx_no": "transaction number",
    "other": "value in a row that the app does not know",
}

# The text rules (core/text_rules.py): name -> label on the page
RULE_LABELS = {
    "kind of value": "Every value fits its label",
    "circle and name": "Circle letters fit the name",
    "same amount": "Both amounts are the same",
    "same name": "Both names are the same",
    "date and ID": "Date fits the ID",
}

_ICONS = {
    "receipt": '<path d="M6 3h12v18l-3-2-3 2-3-2-3 2z"/><path d="M9 8h6M9 12h6M9 16h3"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.8 2.8L16 9.5"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.01"/>',
    "warn": ('<path d="M10.3 4.2L2.6 17.5A2 2 0 0 0 4.3 20.5h15.4a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9.5v4M12 17v.01"/>'),
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/>',
    "lock": '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>',
    "fields": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9h10M7 13h6M7 17h8"/>',
    "repeat": '<path d="M17 2l4 4-4 4"/><path d="M3 11V9a3 3 0 0 1 3-3h15"/><path d="M7 22l-4-4 4-4"/><path d="M21 13v2a3 3 0 0 1-3 3H3"/>',
}

CSS = """
<style>
:root {
  --ui-fg: #2B2B2B; --ui-fg2: #5E5455; --ui-fg3: #85797A;
  --ui-bg2: #F4ECEC; --ui-bg3: #EBDDDE; --ui-line: #EADFDF; --ui-line2: #D6C8C9;
  --ui-primary: #791F25; --ui-wash: #F8EFEF;
  --ui-good: #1D7346; --ui-good-bg: #E5F3EA;
  --ui-bad: #B3261E;  --ui-bad-bg: #FCEAE8;
  --ui-warn: #7F5600; --ui-warn-bg: #FFF3D6;
  --ui-info: #1F5394; --ui-info-bg: #E8F0FA;
  --ui-s1: #2a78d6; --ui-s2: #eb6834;
  --ui-mono: "Source Code Pro", Consolas, Menlo, monospace;
}
.block-container, [data-testid="stMainBlockContainer"] { max-width: 1180px; padding-top: 2.5rem; }
h1 { letter-spacing: -0.01em; }
.ui-lead { color: var(--ui-fg2); font-size: 1.08rem; max-width: 64ch; margin: -0.6rem 0 0.4rem; }
.ui-caption { font-size: 0.88rem; color: var(--ui-fg3); line-height: 1.5; margin: 0 0 0.6rem; }
.ui-mono { font-family: var(--ui-mono); font-size: 0.9em; }
.ui-muted { color: var(--ui-fg3); }

/* sidebar */
.ui-brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.05rem; line-height: 1.2; margin: 0 0 1rem; color: var(--ui-fg); }
.ui-brand-mark { width: 36px; height: 36px; border-radius: 8px; background: var(--ui-primary); color: #FFFFFF; display: grid; place-items: center; flex: none; }
.ui-brand-mark svg { width: 20px; height: 20px; }
.ui-brand small { display: block; font-weight: 400; font-size: 0.82rem; color: var(--ui-fg2); }
.ui-side { font-size: 0.88rem; color: var(--ui-fg2); line-height: 1.5; display: flex; flex-direction: column; gap: 16px; margin-top: 0.75rem; }
.ui-side-lbl { display: block; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ui-fg3); margin-bottom: 4px; }
.ui-banks { display: flex; gap: 6px; flex-wrap: wrap; }
.ui-banks span { font-size: 0.78rem; font-weight: 600; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--ui-line2); color: var(--ui-fg2); }
.ui-priv { display: flex; gap: 8px; }
.ui-priv svg { width: 16px; height: 16px; flex: none; margin-top: 3px; color: var(--ui-fg3); }
.ui-foot { font-size: 0.78rem; color: var(--ui-fg3); border-top: 1px solid var(--ui-line); padding-top: 12px; }

/* result card */
.ui-verdict { display: flex; gap: 14px; padding: 16px 18px; border-radius: 10px; align-items: flex-start; margin-bottom: 0.75rem; }
.ui-verdict > svg { width: 30px; height: 30px; flex: none; margin-top: 2px; }
.ui-verdict.bad { background: var(--ui-bad-bg); color: var(--ui-bad); }
.ui-verdict.good { background: var(--ui-good-bg); color: var(--ui-good); }
.ui-verdict.warn { background: var(--ui-warn-bg); color: var(--ui-warn); }
.ui-verdict ul { color: var(--ui-fg); margin: 6px 0 0; padding-left: 1.1rem; }
.ui-eyebrow { display: block; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; }
.ui-word { display: block; font-size: 1.9rem; font-weight: 700; line-height: 1.15; margin: 2px 0 4px; }
.ui-verdict p { color: var(--ui-fg); margin: 0; }

/* alerts */
.ui-alert { display: flex; gap: 12px; padding: 12px 16px; border-radius: 10px; align-items: flex-start; line-height: 1.5; margin-bottom: 0.75rem; color: var(--ui-fg); }
.ui-alert > svg { width: 18px; height: 18px; flex: none; margin-top: 3px; }
.ui-alert p, .ui-alert ul { margin: 0; }
.ui-alert ul { padding-left: 1.1rem; margin-top: 4px; }
.ui-alert code { font-size: 0.85em; }
.ui-alert.warn { background: var(--ui-warn-bg); }
.ui-alert.warn > svg, .ui-alert.warn strong { color: var(--ui-warn); }
.ui-alert.info { background: var(--ui-info-bg); }
.ui-alert.info > svg, .ui-alert.info strong { color: var(--ui-info); }
.ui-alert.bad { background: var(--ui-bad-bg); }
.ui-alert.bad > svg, .ui-alert.bad strong { color: var(--ui-bad); }
.ui-alert.neutral { background: var(--ui-bg2); color: var(--ui-fg2); }
.ui-alert.neutral > svg { color: var(--ui-fg3); }

/* facts read from the receipt */
.ui-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px 20px; margin: 0.25rem 0 1rem; }
.ui-fact { min-width: 0; }
.ui-fact .k { display: block; font-size: 0.88rem; color: var(--ui-fg2); }
.ui-fact .v { display: block; font-size: 1.55rem; font-weight: 600; line-height: 1.25; overflow-wrap: anywhere; color: var(--ui-fg); }
.ui-fact .v.sm { font-size: 1.1rem; padding-top: 4px; }
.ui-fact .v.mono { font-family: var(--ui-mono); font-size: 1rem; font-weight: 500; padding-top: 5px; }
.ui-fact .v.none { font-size: 1rem; font-weight: 400; color: var(--ui-fg3); padding-top: 5px; }

/* tables */
.ui-head { display: flex; justify-content: space-between; align-items: baseline; gap: 6px 16px; flex-wrap: wrap; margin: 0.5rem 0 0.4rem; }
.ui-head h3 { font-size: 1.1rem; font-weight: 600; margin: 0; padding: 0; }
.ui-table-wrap { overflow-x: auto; border: 1px solid var(--ui-line); border-radius: 10px; margin: 0 0 0.5rem; }
.ui-scores { width: 100%; border-collapse: collapse; font-size: 0.92rem; min-width: 440px; margin: 0; }
.ui-scores th, .ui-scores td { padding: 8px 12px; border: 0; border-bottom: 1px solid var(--ui-line); text-align: left; white-space: nowrap; vertical-align: middle; color: var(--ui-fg); background: transparent; }
.ui-scores thead th { background: var(--ui-bg2); font-weight: 600; color: var(--ui-fg2); font-size: 0.85rem; }
.ui-scores tbody th { font-weight: 600; }
.ui-scores tbody tr:last-child > * { border-bottom: 0; }
.ui-scores tr.flag { background: var(--ui-wash); }
.ui-scores .mono { font-family: var(--ui-mono); font-size: 0.86rem; font-weight: 500; white-space: normal; }
.ui-meter { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; min-width: 160px; }
.ui-track { position: relative; width: 112px; height: 8px; border-radius: 4px; background: var(--ui-bg3); flex: none; display: inline-block; }
.ui-fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; background: var(--ui-fg3); }
.ui-fill.bad { background: var(--ui-bad); }
.ui-cut { position: absolute; top: -3px; bottom: -3px; width: 2px; margin-left: -1px; background: var(--ui-fg); border-radius: 1px; }
.ui-num { font-variant-numeric: tabular-nums; font-weight: 600; min-width: 34px; display: inline-block; }

/* badges */
.ui-chip { display: inline-flex; align-items: center; gap: 4px; font-size: 0.78rem; font-weight: 600; padding: 1px 9px 1px 7px; border-radius: 999px; white-space: nowrap; line-height: 1.6; letter-spacing: 0.02em; }
.ui-chip svg { width: 13px; height: 13px; }
.ui-chip.good { background: var(--ui-good-bg); color: var(--ui-good); }
.ui-chip.bad { background: var(--ui-bad-bg); color: var(--ui-bad); }
.ui-chip.warn { background: var(--ui-warn-bg); color: var(--ui-warn); }
.ui-chip.muted { background: var(--ui-bg2); color: var(--ui-fg2); padding-left: 9px; }
.ui-chip.primary { background: var(--ui-wash); color: var(--ui-primary); padding-left: 9px; }

/* big figures */
.ui-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 16px 24px; margin: 0.5rem 0 1rem; }
.ui-tile { display: flex; flex-direction: column; min-width: 0; }
.ui-tile .l { font-size: 0.88rem; color: var(--ui-fg2); }
.ui-tile .v { font-size: 2rem; font-weight: 600; line-height: 1.2; color: var(--ui-fg); }
.ui-tile .c { font-size: 0.84rem; color: var(--ui-fg3); }

/* empty state */
.ui-get { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 0.5rem 0 0.75rem; }
.ui-get div { display: flex; gap: 10px; align-items: flex-start; padding: 14px 16px; border: 1px solid var(--ui-line); border-radius: 10px; color: var(--ui-fg2); line-height: 1.45; }
.ui-get svg { width: 20px; height: 20px; flex: none; color: var(--ui-primary); margin-top: 1px; }
.ui-get strong { display: block; color: var(--ui-fg); }

/* history rows */
.ui-hist-wrap { overflow-x: auto; border: 1px solid var(--ui-line); border-radius: 10px; margin-bottom: 0.5rem; }
.ui-hist { min-width: 920px; font-size: 0.9rem; }
.ui-hrow { display: grid; grid-template-columns: 78px 150px 78px minmax(150px, 1.3fr) 104px 104px 104px 124px; gap: 12px; align-items: center; padding: 8px 14px; border-bottom: 1px solid var(--ui-line); font-variant-numeric: tabular-nums; color: var(--ui-fg); }
.ui-hhead { background: var(--ui-bg2); color: var(--ui-fg2); font-weight: 600; font-size: 0.84rem; }
.ui-hrow .r { text-align: right; }
.ui-hitem summary { list-style: none; cursor: pointer; }
.ui-hitem summary::-webkit-details-marker { display: none; }
.ui-hitem summary:hover, .ui-hitem[open] summary { background: var(--ui-wash); }
.ui-hitem:last-child summary, .ui-hitem:last-child .ui-hdetail { border-bottom: 0; }
.ui-chev { display: inline-block; width: 7px; height: 7px; border-right: 2px solid var(--ui-fg3); border-bottom: 2px solid var(--ui-fg3); transform: rotate(-45deg); margin-right: 10px; vertical-align: 1px; transition: transform 0.15s; }
.ui-hitem[open] .ui-chev { transform: rotate(45deg); vertical-align: 3px; }
.ui-hdetail { display: flex; flex-wrap: wrap; gap: 16px 48px; padding: 6px 14px 16px 40px; background: var(--ui-wash); border-bottom: 1px solid var(--ui-line); }
.ui-mini { display: grid; grid-template-columns: auto auto auto; gap: 6px 14px; align-items: center; font-size: 0.86rem; }
.ui-mini .ui-track { width: 96px; }
.ui-meta { display: flex; flex-direction: column; gap: 8px; font-size: 0.86rem; }
.ui-meta .k { display: block; color: var(--ui-fg3); font-size: 0.78rem; }

/* model page */
.ui-readout { display: flex; flex-wrap: wrap; gap: 12px 36px; align-items: center; margin: 0.25rem 0 0.5rem; }
.ui-ro .v { font-size: 2rem; font-weight: 600; line-height: 1.15; display: flex; align-items: center; gap: 10px; color: var(--ui-fg); }
.ui-ro .l { font-size: 0.88rem; color: var(--ui-fg2); }
.ui-ro-side { font-size: 0.95rem; color: var(--ui-fg2); max-width: 48ch; line-height: 1.5; }
.ui-key { width: 18px; height: 2px; border-radius: 1px; position: relative; display: inline-block; flex: none; }
.ui-key::after { content: ""; position: absolute; left: 50%; top: 50%; width: 8px; height: 8px; border-radius: 50%; transform: translate(-50%, -50%); background: inherit; }
.ui-key.k1 { background: var(--ui-s1); }
.ui-key.k2 { background: var(--ui-s2); }
.ui-legend { display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 0.88rem; color: var(--ui-fg2); margin-top: 0.5rem; }
.ui-legend span { display: inline-flex; align-items: center; gap: 8px; }
.ui-steps { list-style: none; counter-reset: s; margin: 0.25rem 0 0; padding: 0; display: grid; gap: 14px; max-width: 76ch; }
.ui-steps li { counter-increment: s; display: grid; grid-template-columns: 28px minmax(0, 1fr); gap: 14px; align-items: start; color: var(--ui-fg2); margin: 0; }
.ui-steps li::before { content: counter(s); width: 28px; height: 28px; border-radius: 50%; background: var(--ui-wash); color: var(--ui-primary); font-weight: 700; display: grid; place-items: center; font-size: 0.88rem; }
.ui-steps strong { color: var(--ui-fg); }
.ui-kv { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 10px 20px; margin: 0.25rem 0 0; }
.ui-kv dt { color: var(--ui-fg2); }
.ui-kv dd { margin: 0; color: var(--ui-fg); }
.ui-kv dd span { color: var(--ui-fg3); }
.ui-lims { margin: 0.25rem 0 0; padding-left: 20px; color: var(--ui-fg2); }
.ui-lims li { margin-bottom: 6px; }
.ui-rule { border: 0; border-top: 1px solid var(--ui-line); margin: 1.75rem 0 1.25rem; }
</style>
"""


def icon(name: str) -> str:
    """Inline SVG icon (stroke style, follows the text colour)."""
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>')


def esc(text: object) -> str:
    """Escape text for HTML."""
    return html.escape(str(text))


def code_spans(text: str) -> str:
    """Escape text and turn `backticks` into <code>."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def render(markup: str) -> None:
    """Show an HTML snippet. Lines are joined so Markdown never treats indentation as code."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def lead(text: str) -> None:
    render(f'<p class="ui-lead">{esc(text)}</p>')


def caption(text: str) -> None:
    render(f'<p class="ui-caption">{esc(text)}</p>')


def alert(kind: str, body_html: str, icon_name: str | None = None) -> str:
    """Alert box. kind: warn, info, bad or neutral. body_html must already be escaped."""
    default = {"warn": "warn", "info": "info", "bad": "alert", "neutral": "info"}[kind]
    return f'<div class="ui-alert {kind}">{icon(icon_name or default)}<div>{body_html}</div></div>'


def chip(kind: str, text: str, icon_name: str | None = None) -> str:
    """Small badge. kind: good, bad, warn, muted or primary."""
    return f'<span class="ui-chip {kind}">{icon(icon_name) if icon_name else ""}{esc(text)}</span>'


STATE_WORDS = {"GENUINE": "Genuine", "CHECK": "Please check", "EDITED": "Edited"}


def result_chip(state: str) -> str:
    """Badge for EDITED, CHECK or GENUINE."""
    kind, icon_name = {"EDITED": ("bad", "alert"), "CHECK": ("warn", "warn")}.get(state, ("good", "check"))
    return chip(kind, STATE_WORDS[state], icon_name)


def meter(score: float, cutoff: float | None) -> str:
    """Score bar with the cut-off marked on it (no mark when the cut-off is unknown)."""
    fill = "ui-fill bad" if cutoff is not None and score >= cutoff else "ui-fill"
    cut = f'<span class="ui-cut" style="left:{cutoff * 100:.1f}%"></span>' if cutoff is not None else ""
    return (f'<span class="ui-track" aria-hidden="true"><span class="{fill}" '
            f'style="width:{max(0.0, min(1.0, score)) * 100:.0f}%"></span>{cut}</span>')


def tiles(items: list[tuple[str, str, str]]) -> str:
    """Row of big figures: (label, value, caption)."""
    cells = "".join(f'<div class="ui-tile"><span class="l">{esc(label)}</span><span class="v">{esc(value)}</span>'
                    f'<span class="c">{esc(note)}</span></div>' for label, value, note in items)
    return f'<div class="ui-tiles">{cells}</div>'


def setup_page(title: str) -> None:
    """Page config, theme CSS and the sidebar. Call first on every page."""
    st.set_page_config(page_title=f"{title} · Receipt Check", page_icon=":material/receipt_long:",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    _sidebar()


def _sidebar() -> None:
    with st.sidebar:
        render(f'<div class="ui-brand"><span class="ui-brand-mark">{icon("receipt")}</span>'
               '<span>Receipt Check<small>Was this receipt edited?</small></span></div>')
        st.page_link("app.py", label="Verify", icon=":material/verified_user:")
        st.page_link("pages/1_History.py", label="History", icon=":material/history:")
        st.page_link("pages/2_Model.py", label="Model", icon=":material/bar_chart:")
        render(f"""
            <div class="ui-side">
              <div><span class="ui-side-lbl">Supported layouts</span>
                <div class="ui-banks"><span>ABA</span><span>ACLEDA</span><span>WING</span></div></div>
              <div class="ui-priv">{icon("lock")}<span>Receipt images are never saved. Only the
                details read from them and a fingerprint are kept.</span></div>
              <div>Use this as a helper, not a final judge. When a receipt is flagged, check the
                payment in your bank app.</div>
              <div class="ui-foot">Class M1 project · EfficientNet-B0 model</div>
            </div>""")
