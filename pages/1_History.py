"""History page.

Feature 3: show past checks from the database, with filters by date and result.
A check can be deleted (for test checks before a demo).
Owner: Doung Rachana. Uses core.db.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import ui
from core import config, db

ui.setup_page("History")


def row_html(check: db.Check, cutoff: float | None) -> str:
    used = (ui.chip("warn", f"Same as #{check.duplicate_of}", "warn") if check.duplicate_of
            else '<span class="ui-muted">—</span>')
    summary = (
        f'<summary class="ui-hrow"><span><span class="ui-chev" aria-hidden="true"></span>#{check.id}</span>'
        f'<span>{check.checked_at.day} {check.checked_at:%b %Y, %H:%M}</span>'
        f'<span>{ui.esc(check.bank_layout or "—")}</span>'
        f'<span class="ui-mono">{ui.esc(check.trx_id or "—")}</span>'
        f'<span class="r">{ui.esc(check.amount or "—")}</span>'
        f'<span>{ui.result_chip(check.state)}</span>'
        f'<span class="r">{check.max_score:.2f}</span><span>{used}</span></summary>')
    order = [n for n in config.FIELDS if n in check.field_scores]
    order += [n for n in check.field_scores if n not in config.FIELDS]  # from an older version
    mini = "".join(
        f'<span>{ui.esc(config.FIELDS.get(name, name))}</span>{ui.meter(check.field_scores[name], cutoff)}'
        f'<span class="ui-num">{check.field_scores[name]:.2f}</span>'
        for name in order)
    sha = check.image_sha256
    repeat = (f'<div><span class="k">Used before</span>Same receipt as check #{check.duplicate_of}</div>'
              if check.duplicate_of else "")
    warned = (f'<div><span class="k">Please check</span>{ui.esc("; ".join(check.warnings))}</div>'
              if check.warnings else "")
    detail = (f'<div class="ui-hdetail"><div class="ui-mini">{mini}</div><div class="ui-meta">'
              f'<div><span class="k">Image fingerprint (SHA-256)</span><span class="ui-mono">{sha[:6]}…{sha[-6:]}</span></div>'
              f'{warned}{repeat}<div><span class="k">Date on the receipt</span>{ui.esc(check.date_text or "—")}</div>'
              '<div><span class="k">Image</span>Not stored</div></div></div>')
    return f'<details class="ui-hitem">{summary}{detail}</details>'


def table_html(checks: list[db.Check], cutoff: float | None) -> str:
    head = ('<div class="ui-hrow ui-hhead"><span>Check</span><span>Checked at</span><span>Layout</span>'
            '<span>Transaction ID</span><span class="r">Amount</span><span>Result</span>'
            '<span class="r">Highest score</span><span>Used before</span></div>')
    rows = "".join(row_html(c, cutoff) for c in checks)
    return f'<div class="ui-hist-wrap"><div class="ui-hist">{head}{rows}</div></div>'


def to_csv(checks: list[db.Check]) -> bytes:
    frame = pd.DataFrame([{
        "check": c.id, "checked_at": c.checked_at.isoformat(sep=" "), "bank_layout": c.bank_layout,
        "trx_id": c.trx_id, "amount": c.amount, "date_on_receipt": c.date_text, "result": c.state,
        "highest_score": round(c.max_score, 4), "warnings": "; ".join(c.warnings), "same_as_check": c.duplicate_of,
    } for c in checks])
    return frame.to_csv(index=False).encode("utf-8")


st.title("History")
ui.lead("Every check saved in the database, newest first. Click a row to see its field scores.")
if "h_deleted" in st.session_state:  # set by the Delete button below, shown after the rerun
    st.toast(f"Check #{st.session_state.pop('h_deleted')} deleted.", icon=":material/check:")

c1, c2, c3, c4, c5 = st.columns([1, 1, 1.5, 1.4, 1.1], vertical_alignment="bottom")
result_pick = c1.selectbox("Result", ["All", *ui.STATE_WORDS.values()], key="h_result")
layout_pick = c2.selectbox("Bank layout", ["All", *config.BANK_LAYOUTS], key="h_layout")
dates = c3.date_input("Checked between", value=(), format="DD/MM/YYYY", key="h_dates")
query = c4.text_input("Transaction ID", placeholder="Search by ID", key="h_query")
only_used = c5.toggle("Only used before", key="h_used")

picked_dates = list(dates) if isinstance(dates, (list, tuple)) else [dates]
filters = db.Filters(
    result=next((state for state, word in ui.STATE_WORDS.items() if word == result_pick), None),
    bank_layout=None if layout_pick == "All" else layout_pick,
    date_from=picked_dates[0] if len(picked_dates) >= 1 else None,
    date_to=picked_dates[1] if len(picked_dates) >= 2 else None,
    trx_query=query or None,
    only_duplicates=only_used,
)
filtered = filters != db.Filters()
checks = db.list_checks(filters)

edited = sum(c.state == db.EDITED for c in checks)
used = sum(c.duplicate_of is not None for c in checks)


def share(n: int) -> str:
    return f"{n / len(checks):.0%} of checks shown" if checks else "—"


ui.render(ui.tiles([
    ("Checks", str(len(checks)), "Matching the filters" if filtered else "All checks"),
    ("Edited", str(edited), share(edited)),
    ("Used before", str(used), share(used)),
]))

if not checks:
    if filtered:
        ui.render(ui.alert("info", "No checks match these filters. Change or clear them to see more."))
    else:
        ui.render(ui.alert("info", "<strong>No checks yet.</strong> Verify a receipt and it will show up here."))
        st.page_link("app.py", label="Verify a receipt", icon=":material/verified_user:")
    st.stop()

shown = checks[:config.HISTORY_MAX_ROWS]
ui.render(table_html(shown, config.RECEIPT_CUTOFF))
if len(checks) > len(shown):
    ui.caption(f"Showing the newest {len(shown)} of {len(checks)} checks. Use the filters to find older ones.")
st.download_button("Download as CSV", to_csv(checks), file_name="receipt-checks.csv", mime="text/csv",
                   icon=":material/download:")

with st.expander("Delete a check", icon=":material/delete:"):
    ui.caption("For removing test checks, for example before a demo. This cannot be undone.")
    by_id = {c.id: c for c in checks}
    pick = st.selectbox("Check", list(by_id), key="h_delete_pick",
                        format_func=lambda i: f"#{i} · {by_id[i].trx_id or 'no transaction ID'} · "
                                              f"{ui.STATE_WORDS[by_id[i].state]}")
    sure = st.checkbox(f"Yes, delete check #{pick}", key="h_delete_sure")
    if st.button("Delete", type="primary", disabled=not sure, key="h_delete",
                 icon=":material/delete:"):
        db.delete_check(pick)
        del st.session_state["h_delete_sure"]
        st.session_state["h_deleted"] = pick
        st.rerun()
