"""Verify page (home).

Features 1, 2 and 4: upload a receipt, read its details, show Genuine / Please check / Edited with
field scores and text checks, and warn if this receipt was already used.
Owner: Niem Vannara. Uses core.ocr, core.preprocess, core.detector and core.db (via core.pipeline).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

import ui
from core import config, db, detector, groups, ocr, pipeline, text_rules

ui.setup_page("Verify")


@st.cache_resource(show_spinner="Loading the model…")
def get_model() -> Any:
    return detector.load_model()


@st.cache_resource(show_spinner="Loading the text reader. The first time can take a minute…")
def get_reader() -> Any:
    return ocr.load_reader()


def setup_problems() -> list[str]:
    """Everything that stops a check from running."""
    return [p for p in (detector.model_problem(), ocr.ocr_problem()) if p]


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
    changed = [ui.esc(g.message) for g in result.rows if g.status == groups.EDITED]
    if result.result == detector.EDITED:
        body = " ".join(changed) + " " if changed else ""
        if flagged:
            names = [ui.FIELD_IN_SENTENCE[f.name] for f in flagged]
            listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            score_part = "Its score" if len(names) == 1 else "The highest score"
            body += (f"The {ui.esc(listed)} {'looks' if len(names) == 1 else 'look'} edited. {score_part}, "
                     f"<b>{max(f.score for f in flagged):.2f}</b>, is at or above the cut-off of {cutoff}. ")
        body += "".join(f"{ui.esc(r.message)} " for r in result.broken)
        body += "Check this payment another way before you accept it."
        return (f'<div class="ui-verdict bad" role="status">{ui.icon("alert")}<div>'
                f'<span class="ui-eyebrow">Result</span><span class="ui-word">Edited</span><p>{body}</p></div></div>')
    if result.state == db.CHECK:
        def names(keys: list[str]) -> str:
            return ui.esc(", ".join(ui.FIELD_IN_SENTENCE[key] for key in keys))

        reasons = []
        if result.small:
            reasons.append(f"The picture is too small. The model needs at least {config.MIN_WIDTH} pixels in width. Ask for "
                           "the original screenshot, sent as a file.")
            if result.unsure:
                reasons.append(f"The model marks the {names(result.unsure)}, but on a small picture it is often wrong.")
        else:
            if result.khmer_rows:
                reasons.append("This ACLEDA receipt is in Khmer. The model has not learned enough of these yet, so it cannot "
                               "say if it is real or edited.")
            elif result.unsure:
                reasons.append(f"The app cannot check the {names(result.unsure)}: it is in Khmer or too long for one line.")
            if result.moving:
                reasons.append(f"The model marks the {names(result.moving)}, but not on most of its five looks. "
                               "Compare it with your bank app.")
        if not result.layout:
            reasons.append("The app does not know this layout. The model only learned ABA, ACLEDA and WING receipts.")
        reasons += [ui.esc(g.message) for g in result.wrong_rows]
        reasons += [ui.esc(text) for text in result.layout_problems] + [ui.esc(r.message) for r in result.problems]
        if result.missing:
            reasons.append(f"The app could not find the {names(result.missing)}.")
        items = "".join(f"<li>{r}</li>" for r in reasons)
        return (f'<div class="ui-verdict warn" role="status">{ui.icon("warn")}<div>'
                '<span class="ui-eyebrow">Result</span><span class="ui-word">Please check</span>'
                '<p>The app is not sure. Check in your bank app that the money arrived before you accept it. '
                f'Why:</p><ul>{items}</ul></div></div>')
    top = max(result.scored, key=lambda f: f.score)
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
    verdict = ui.STATE_WORDS[earlier.state]
    return ui.alert("warn", f"<strong>Used before.</strong> {what} checked {when(earlier.checked_at)} "
                            f"(check #{earlier.id}, {verdict}). A receipt sent twice has no editing marks, "
                            "so it can look genuine. Make sure this is a new payment.")


def facts_html(result: pipeline.CheckResult) -> str:
    def fact(label: str, name: str, style: str) -> str:
        found = result.field(name)
        if found is None:
            return f'<div class="ui-fact"><span class="k">{label}</span><span class="v none">Not found</span></div>'
        return f'<div class="ui-fact"><span class="k">{label}</span><span class="v {style}">{ui.esc(found.text)}</span></div>'

    amount = result.field("amount")
    note = "" if amount is None or text_rules.has_currency(amount.text) else (
        '<p class="ui-caption">The app could not read the currency. Look at the receipt: is it $ or \u17db?</p>')
    return ('<div class="ui-facts">' + fact("Amount", "amount", "") + fact("Date and time", "date", "sm")
            + fact("Transaction ID", "trx_id", "mono") + '</div>' + note)


def scores_html(result: pipeline.CheckResult) -> str:
    rows = ""
    for f in result.scored:
        flag = f.score >= result.receipt_cutoff
        badge = "" if not flag else ui.chip("warn", "Not sure", "warn") if f.name in (*result.unsure, *result.moving) else ui.chip(
            "bad", "Looks edited", "alert")
        row_class = ' class="flag"' if flag else ""
        rows += (f'<tr{row_class}><th scope="row">{ui.esc(f.label)}</th>'
                 f'<td class="mono">{ui.esc(f.text)}</td><td><div class="ui-meter">'
                 f'{ui.meter(f.score, result.receipt_cutoff)}<span class="ui-num">{f.score:.2f}</span>{badge}</div></td></tr>')
    return ('<div class="ui-head"><h3>Field scores</h3><span class="ui-caption">0 = looks untouched · '
            '1 = looks edited</span></div><div class="ui-table-wrap"><table class="ui-scores"><thead><tr>'
            '<th scope="col">Field</th><th scope="col">Text read</th><th scope="col">Edit score</th>'
            f'</tr></thead><tbody>{rows}</tbody></table></div>')


def rules_html(result: pipeline.CheckResult) -> str:
    """The layout, group and text checks: do the labels and values fit together?"""
    chips = {text_rules.OK: ui.chip("good", "OK", "check"), text_rules.PROBLEM: ui.chip("warn", "Please check", "warn"),
             text_rules.NOT_CHECKED: ui.chip("muted", "Not checked")}
    states = [g.status for g in result.rows]
    readable = groups.OK in states  # labels in Khmer cannot be read
    label_chip = (ui.chip("bad", "Edited", "alert") if groups.EDITED in states else chips[text_rules.PROBLEM]
                  if groups.PROBLEM in states else chips[text_rules.OK if readable else text_rules.NOT_CHECKED])
    layout_chip = chips[text_rules.PROBLEM if result.layout_problems else text_rules.OK if readable else text_rules.NOT_CHECKED]
    checks = [(f"Labels of the {len(states)} groups" if states else "Labels of the groups", bool(result.wrong_rows), label_chip),
              ("Rows and title fit the layout", bool(result.layout_problems), layout_chip)]
    checks += [(ui.RULE_LABELS[r.name], r.status == text_rules.PROBLEM,
                ui.chip("bad", "Does not fit", "alert") if r in result.broken else chips[r.status]) for r in result.rules]
    rows = "".join(f'<tr{" class=flag" if wrong else ""}><th scope="row">{ui.esc(name)}</th><td>{chip}</td></tr>'
                   for name, wrong, chip in checks)
    return ('<div class="ui-head"><h3>Layout and group checks</h3><span class="ui-caption">Do the labels and values fit '
            'together?</span></div>'
            f'<div class="ui-table-wrap"><table class="ui-scores"><tbody>{rows}</tbody></table></div>')


def saved_html(result: pipeline.CheckResult) -> str:
    sha = result.image_sha256
    return ui.alert("neutral", f"Saved to History as check #{result.check_id}. The image was not saved, "
                               f'only its fingerprint <span class="ui-mono">{sha[:6]}…{sha[-6:]}</span>.', "lock")


EMPTY_HTML = f"""
<div class="ui-get">
  <div>{ui.icon("check")}<span><strong>Genuine, Please check or Edited</strong>A clear answer for the whole receipt.</span></div>
  <div>{ui.icon("search")}<span><strong>Details read for you</strong>Amount, date and transaction ID.</span></div>
  <div>{ui.icon("fields")}<span><strong>A score for each field</strong>See which part looks edited.</span></div>
  <div>{ui.icon("repeat")}<span><strong>Used-before warning</strong>When the same receipt comes back.</span></div>
</div>"""


# --- Checking ------------------------------------------------------------------------------------

def status_label(result: pipeline.CheckResult) -> str:
    layout = f"{result.layout} layout" if result.layout else "layout not recognised"
    return f"Check complete · {layout} · {len(result.fields)} fields read"


def run_check(data: bytes) -> pipeline.CheckResult | str:
    """Run the full check inside a status box. Returns the result, or an error message."""
    with st.status("Checking receipt…", expanded=True) as status:
        try:
            reader = get_reader()
            model = get_model()
            result = pipeline.verify_receipt(
                data, reader=reader, scorer=lambda inputs: detector.score_fields(model, inputs),
                receipt_cutoff=config.RECEIPT_CUTOFF, on_step=status.write)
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

problems = setup_problems()

if data is None:
    if problems:
        ui.render(setup_html(problems))
    ui.render(EMPTY_HTML)
    ui.caption("The image is never saved. Only the details read from it and a fingerprint are kept.")
    st.stop()

if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
    ui.render(ui.alert("bad", f"<strong>This file is too large.</strong> The limit is {config.MAX_UPLOAD_MB} MB."))
    st.stop()

if problems:
    left, right = st.columns([1, 1.7], gap="large")
    with left:
        st.image(data, width="stretch")
    with right:
        ui.render(setup_html(problems))
    st.stop()

outcome = st.session_state["checks"].get(run_key)
if outcome is None:
    outcome = run_check(data)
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
    toggle1, toggle2 = st.columns(2)
    show_boxes = toggle1.toggle("Show values", value=True, key="show_boxes")
    show_groups = toggle2.toggle("Show groups", value=True, key="show_groups", disabled=not result.rows)
    shown = pipeline.open_image(data)
    if show_boxes:
        shown = pipeline.draw_field_boxes(shown, result.fields, result.receipt_cutoff, [*result.unsure, *result.moving])
    if show_groups:
        shown = pipeline.draw_group_boxes(shown, result.rows, result.small, result.top_group)
    st.image(shown, width="stretch")
    ui.caption(f"{name}. Green: a value the model checked. Blue: a group, a label and its value. "
               "Red means edited, orange means the app is not sure.")

with right:
    ui.render(verdict_html(result))
    if result.layout is None and result.state == db.EDITED:  # the orange card already says it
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
    ui.render(rules_html(result))
    ui.render(saved_html(result))
    st.page_link("pages/1_History.py", label="Open History", icon=":material/history:")
    with st.expander("How to read this result"):
        st.markdown(
            "Each score, from 0 to 1, is how likely a field is to be edited. The model looks at the "
            "picture of each value, for example at letters in another font, too light, too blurry "
            "or not in line. "
            "When a score reaches the cut-off, the app cuts the field in four other ways and looks again. "
            "The receipt is **Edited** when most of these five looks reach the cut-off.\n\n"
            "The layout and group checks look at the words and numbers. A group is a label and its value. A bank "
            "always prints the same labels, so a changed label makes the receipt **Edited** too. A transaction ID "
            "cannot look like an amount, both amounts must be the same, and the date must fit the transaction ID. "
            "When the amounts or the date do not fit, the receipt is **Edited**. When a name does not fit, a field was "
            "not found or the picture is too small, the result is **Please check**.\n\n"
            "A **Genuine** result does not prove that the money arrived. A receipt made from scratch, "
            "or a real receipt sent twice, has no editing marks. When in doubt, check the payment "
            "notifications in your bank app.")
