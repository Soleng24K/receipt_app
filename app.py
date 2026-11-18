"""Verify page (home).

Features 1, 2 and 4: upload a receipt, read its details, show Genuine / Edited with field scores,
and warn if this receipt was already used.
Owner: Niem Vannara. Uses core.ocr, core.preprocess, core.detector and core.db (via core.pipeline).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

import ui
from core import config, db, detector, metrics, ocr, pipeline

ui.setup_page("Verify")


@st.cache_resource(show_spinner="Loading the model…")
def get_model() -> Any:
    return detector.load_model()


@st.cache_resource(show_spinner="Loading the text reader. The first time can take a minute…")
def get_reader() -> Any:
    return ocr.load_reader()


def setup_problems() -> tuple[list[str], metrics.Cutoffs | None]:
    """Everything that stops a check from running, plus the cut-offs when they can be read."""
    problems = [p for p in (detector.model_problem(), ocr.ocr_problem()) if p]
    cutoffs = None
    try:
        cutoffs = metrics.get_cutoffs(metrics.load_metrics())
    except metrics.MetricsError as err:
        problems.append(str(err))
    return problems, cutoffs


def when(moment: datetime) -> str:
    if moment.date() == datetime.now().date():
        return f"today at {moment:%H:%M}"
    return f"on {moment.day} {moment:%b %Y} at {moment:%H:%M}"


# --- HTML pieces ---------------------------------------------------------------------------------

def setup_html(problems: list[str]) -> str:
    items = "".join(f"<li>{ui.code_spans(p)}</li>" for p in problems)
    return ui.alert("warn", f"<strong>Setup needed before receipts can be checked.</strong><ul>{items}</ul>")


def verdict_html(result: pipeline.CheckResult) -> str:
    cutoff = f"{result.receipt_cutoff:.2f}"
    flagged = result.flagged
    if result.result == detector.EDITED and flagged:
        names = [ui.FIELD_IN_SENTENCE[f.name] for f in flagged]
        listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        score_part = "Its score" if len(names) == 1 else "The highest score"
        body = (f"The {ui.esc(listed)} {'looks' if len(names) == 1 else 'look'} edited. {score_part}, "
                f"<b>{result.max_score:.2f}</b>, is at or above the cut-off of {cutoff}. "
                "Check this payment another way before you accept it.")
        return (f'<div class="ui-verdict bad" role="status">{ui.icon("alert")}<div>'
                f'<span class="ui-eyebrow">Result</span><span class="ui-word">Edited</span><p>{body}</p></div></div>')
    top = max(result.fields, key=lambda f: f.score)
    body = (f"No field looks edited. The highest score is <b>{result.max_score:.2f}</b> "
            f"({ui.esc(ui.FIELD_IN_SENTENCE[top.name])}), below the cut-off of {cutoff}.")
    return (f'<div class="ui-verdict good" role="status">{ui.icon("check")}<div>'
            f'<span class="ui-eyebrow">Result</span><span class="ui-word">Genuine</span><p>{body}</p></div></div>')


def duplicate_html(dup: db.Duplicate) -> str:
    earlier = dup.check
    if dup.same_image and dup.same_trx:
        what = "The same image and transaction ID were"
    elif dup.same_trx:
        what = "The same transaction ID was"
    else:
        what = "The same image was"
    verdict = "Edited" if earlier.result == detector.EDITED else "Genuine"
    return ui.alert("warn", f"<strong>Used before.</strong> {what} checked {when(earlier.checked_at)} "
                            f"(check #{earlier.id}, {verdict}). A receipt sent twice has no editing marks, "
                            "so it can look genuine. Make sure this is a new payment.")


def facts_html(result: pipeline.CheckResult) -> str:
    def fact(label: str, name: str, style: str) -> str:
        found = result.field(name)
        if found is None:
            return f'<div class="ui-fact"><span class="k">{label}</span><span class="v none">Not found</span></div>'
        return f'<div class="ui-fact"><span class="k">{label}</span><span class="v {style}">{ui.esc(found.text)}</span></div>'

    return ('<div class="ui-facts">' + fact("Amount", "amount", "") + fact("Date and time", "date", "sm")
            + fact("Transaction ID", "trx_id", "mono") + '</div>')


def scores_html(result: pipeline.CheckResult) -> str:
    rows = ""
    for f in result.fields:
        flag = f.score >= result.receipt_cutoff
        badge = ui.chip("bad", "Looks edited", "alert") if flag else ""
        row_class = ' class="flag"' if flag else ""
        rows += (f'<tr{row_class}><th scope="row">{ui.esc(f.label)}</th>'
                 f'<td class="mono">{ui.esc(f.text)}</td><td><div class="ui-meter">'
                 f'{ui.meter(f.score, result.receipt_cutoff)}<span class="ui-num">{f.score:.2f}</span>{badge}</div></td></tr>')
    return ('<div class="ui-head"><h3>Field scores</h3><span class="ui-caption">0 = looks untouched · '
            '1 = looks edited</span></div><div class="ui-table-wrap"><table class="ui-scores"><thead><tr>'
            '<th scope="col">Field</th><th scope="col">Text read</th><th scope="col">Edit score</th>'
            f'</tr></thead><tbody>{rows}</tbody></table></div>')


def saved_html(result: pipeline.CheckResult) -> str:
    sha = result.image_sha256
    return ui.alert("neutral", f"Saved to History as check #{result.check_id}. The image was not saved, "
                               f'only its fingerprint <span class="ui-mono">{sha[:6]}…{sha[-6:]}</span>.', "lock")


EMPTY_HTML = f"""
<div class="ui-get">
  <div>{ui.icon("check")}<span><strong>Genuine or Edited</strong>A clear answer for the whole receipt.</span></div>
  <div>{ui.icon("search")}<span><strong>Details read for you</strong>Amount, date and transaction ID.</span></div>
  <div>{ui.icon("fields")}<span><strong>A score for each field</strong>See which part looks edited.</span></div>
  <div>{ui.icon("repeat")}<span><strong>Used-before warning</strong>When the same receipt comes back.</span></div>
</div>"""


# --- Checking ------------------------------------------------------------------------------------

def status_label(result: pipeline.CheckResult) -> str:
    layout = f"{result.layout} layout" if result.layout else "layout not recognised"
    return f"Check complete · {layout} · {len(result.fields)} fields read"


def run_check(data: bytes, cutoffs: metrics.Cutoffs) -> pipeline.CheckResult | str:
    """Run the full check inside a status box. Returns the result, or an error message."""
    with st.status("Checking receipt…", expanded=True) as status:
        try:
            reader = get_reader()
            model = get_model()
            result = pipeline.verify_receipt(
                data, reader=reader, scorer=lambda inputs: detector.score_fields(model, inputs),
                receipt_cutoff=cutoffs.receipt, on_step=status.write)
        except (pipeline.ReceiptError, detector.ModelError) as err:
            status.update(label="Could not check this receipt", state="error", expanded=False)
            return str(err)
        except Exception as err:  # noqa: BLE001 - show the problem instead of a raw traceback
            status.update(label="Could not check this receipt", state="error", expanded=False)
            return f"Something went wrong while checking: {err}"
        status.update(label=status_label(result), state="complete", expanded=False)
        return result


def on_upload() -> None:
    st.session_state["demo_pick"] = None


def on_demo() -> None:
    st.session_state["upload_gen"] += 1   # a new key clears the uploader
    st.session_state["demo_runs"] += 1    # picking a demo again runs a new check


def demo_label(file_name: str) -> str:
    stem = file_name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    return stem[:1].upper() + stem[1:]


# --- Page ----------------------------------------------------------------------------------------

st.session_state.setdefault("upload_gen", 0)
st.session_state.setdefault("demo_runs", 0)
st.session_state.setdefault("checks", {})

st.title("Verify a receipt")
ui.lead("Upload a payment screenshot from ABA, ACLEDA or WING. The app reads the details and checks "
        "each field for signs of editing.")

uploaded = st.file_uploader("Receipt screenshot", type=list(config.IMAGE_TYPES),
                            key=f"upload_{st.session_state['upload_gen']}", on_change=on_upload,
                            help=f"PNG or JPG, up to {config.MAX_UPLOAD_MB} MB.")
demos = pipeline.demo_receipts()
pick = None
if demos:
    pick = st.pills("Or try a demo receipt", [p.name for p in demos], format_func=demo_label,
                    key="demo_pick", on_change=on_demo)

if uploaded is not None:
    data, name, run_key = uploaded.getvalue(), uploaded.name, f"upload:{uploaded.file_id}"
elif pick:
    data, name = (config.DEMO_DIR / pick).read_bytes(), pick
    run_key = f"demo:{pick}:{st.session_state['demo_runs']}"
else:
    data = None

problems, cutoffs = setup_problems()

if data is None:
    if problems:
        ui.render(setup_html(problems))
    ui.render(EMPTY_HTML)
    ui.caption("The image is never saved. Only the details read from it and a fingerprint are kept.")
    st.stop()

if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
    ui.render(ui.alert("bad", f"<strong>This file is too large.</strong> The limit is {config.MAX_UPLOAD_MB} MB."))
    st.stop()

if problems or cutoffs is None:
    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.image(data, width="stretch")
    with right:
        ui.render(setup_html(problems))
    st.stop()

outcome = st.session_state["checks"].get(run_key)
if outcome is None:
    outcome = run_check(data, cutoffs)
    st.session_state["checks"][run_key] = outcome
elif isinstance(outcome, str):
    st.status("Could not check this receipt", state="error", expanded=False)
else:
    st.status(status_label(outcome), state="complete", expanded=False)

left, right = st.columns([1, 1.7], gap="large")

if isinstance(outcome, str):
    with left:
        st.image(data, width="stretch")
    with right:
        ui.render(ui.alert("bad", f"<strong>Could not check this receipt.</strong> {ui.esc(outcome)}"))
    st.stop()

result: pipeline.CheckResult = outcome
with left:
    show_boxes = st.toggle("Show field boxes", value=True, key="show_boxes")
    image = pipeline.open_image(data)
    shown = pipeline.draw_field_boxes(image, result.fields, result.receipt_cutoff) if show_boxes else image
    st.image(shown, width="stretch")
    ui.caption(f"{name}. The boxes show the area the model read for each field. "
               "Red means the field looks edited.")

with right:
    ui.render(verdict_html(result))
    if result.layout is None:
        ui.render(ui.alert("warn", "<strong>Layout not recognised.</strong> The model only knows ABA, "
                                   "ACLEDA and WING receipts, so treat this result with care."))
    if result.duplicate is not None:
        ui.render(duplicate_html(result.duplicate))
    if result.field("trx_id") is None:
        ui.render(ui.alert("info", "No transaction ID was found, so the used-before check could only "
                                   "compare the image fingerprint."))
    ui.render(facts_html(result))
    ui.render(scores_html(result))
    ui.caption(f"The dark line on each bar is the cut-off ({result.receipt_cutoff:.2f}). A field at or "
               "above it makes the receipt Edited.")
    ui.render(saved_html(result))
    st.page_link("pages/1_History.py", label="Open History", icon=":material/history:")
    with st.expander("How to read this result"):
        st.markdown(
            "Each score is the model's estimate, from 0 to 1, that a field was edited. The receipt is "
            "marked **Edited** when its highest field score reaches the cut-off.\n\n"
            "A **Genuine** result does not prove that the money arrived. A receipt made from scratch, "
            "or a real receipt sent twice, has no editing marks. When in doubt, check the payment "
            "notifications in your bank app.")
