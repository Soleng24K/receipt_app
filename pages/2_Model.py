"""Model page.

Feature 5: show the model results (model/metrics.json) and the cut-off trade-off
(model/cutoff_table.csv), plus a short note on how it works and its limitations.
Both files are optional. The cut-off in use is always config.RECEIPT_CUTOFF.
Owner: Thy Sovanrina.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import ui
from core import config, metrics

ui.setup_page("Model")

S1, S2 = "#2a78d6", "#eb6834"          # caught (recall), flagged (false alarms)
INK, INK2, INK3, GRID = "#2B2B2B", "#5E5455", "#85797A", "#EFE7E7"
FONT = '"Source Sans", "Source Sans Pro", sans-serif'   # Streamlit's own font name
CAUGHT, FLAGGED = "Edited receipts caught", "Genuine receipts flagged"


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def num(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def about(count: int) -> str:
    return f"about {count}" if count else "almost none"


def trade_off_chart(table: pd.DataFrame, cut: float, recall: float, false_alarm: float) -> alt.LayerChart:
    long = table.melt(id_vars="cutoff", value_vars=["recall", "false_alarm_rate"],
                      var_name="series", value_name="rate")
    long["Series"] = long["series"].map({"recall": CAUGHT, "false_alarm_rate": FLAGGED})
    colour = alt.Color("Series:N", scale=alt.Scale(domain=[CAUGHT, FLAGGED], range=[S1, S2]), legend=None)
    x = alt.X("cutoff:Q", title="Receipt cut-off", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".1f", values=[0, 0.2, 0.4, 0.6, 0.8, 1.0], grid=False,
                            domainColor="#CDBFC0", tickColor="#CDBFC0"))
    y = alt.Y("rate:Q", title=None, scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1], gridColor=GRID,
                            domain=False, ticks=False))

    lines = alt.Chart(long).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(x=x, y=y, color=colour)
    ends = long.sort_values("cutoff").groupby("Series").tail(1).assign(
        short=lambda d: d["Series"].map({CAUGHT: "Caught", FLAGGED: "Flagged"}))
    end_dots = alt.Chart(ends).mark_point(filled=True, size=60, opacity=1, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=colour)
    end_text = alt.Chart(ends).mark_text(align="left", dx=9, color=INK2, fontSize=12.5, font=FONT).encode(
        x=x, y=y, text="short:N")

    marker = pd.DataFrame({"cutoff": [cut], "label": [f"{cut:.2f}"]})
    rule = alt.Chart(marker).mark_rule(color=INK2, strokeWidth=1).encode(x=x)
    rule_text = alt.Chart(marker).mark_text(dy=-10, color=INK, fontWeight="bold", fontSize=12.5, font=FONT).encode(
        x=x, y=alt.value(0), text="label:N")
    points = alt.Chart(pd.DataFrame({"cutoff": [cut, cut], "rate": [recall, false_alarm],
                                     "Series": [CAUGHT, FLAGGED]})).mark_point(
        filled=True, size=110, opacity=1, stroke="white", strokeWidth=2).encode(x=x, y=y, color=colour)

    hover = alt.selection_point(fields=["cutoff"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    hover_rule = alt.Chart(table).mark_rule(color=INK3, strokeWidth=1).encode(
        x=x,
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("cutoff:Q", title="Cut-off", format=".2f"),
                 alt.Tooltip("recall:Q", title="Caught", format=".1%"),
                 alt.Tooltip("false_alarm_rate:Q", title="Flagged", format=".1%")],
    ).add_params(hover)

    return (alt.layer(lines, hover_rule, rule, rule_text, points, end_dots, end_text)
            .properties(height=320, padding={"left": 4, "right": 56, "top": 22, "bottom": 4})
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=INK3, titleColor=INK3, labelFont=FONT, titleFont=FONT,
                            labelFontSize=12, titleFontSize=12.5, titleFontWeight="normal", labelPadding=6))


STEPS_HTML = """
<ol class="ui-steps">
  <li><div><strong>Find the fields.</strong> OCR works out the bank layout and finds the box and text of
    each field: the amounts, the date, names, accounts, IDs and the bank.</div></li>
  <li><div><strong>Crop each field.</strong> The OCR box is tightened to the text, padded a little, cut
    from the screenshot, and fitted into 128 × 512 pixels.</div></li>
  <li><div><strong>Score each field.</strong> An EfficientNet-B0 model looks at each crop and gives the
    chance, from 0 to 1, that the field was edited.</div></li>
  <li><div><strong>Check the layout and the groups.</strong> A group is a label and its value. Every row must
    have the label that this bank prints there, in the same letters as the other labels.</div></li>
  <li><div><strong>Compare the text.</strong> Every value must fit its label, both amounts and both names
    must be the same, and the date must fit the date inside an ACLEDA or WING ID.</div></li>
  <li><div><strong>Decide.</strong> If the highest field score reaches the cut-off or a label was changed, the
    receipt is Edited. If a row or the text does not fit, a field was not found or the picture is too small,
    the result is Please check. Otherwise it is Genuine.</div></li>
</ol>"""

DATA_HTML = """
<dl class="ui-kv">
  <dt>Real receipts</dt><dd>144 for training, 41 for checking <span>(most from our own team)</span></dd>
  <dt>Typed values</dt><dd>Random names, numbers and dates <span>(in each bank's own font)</span></dd>
  <dt>Field crops</dt><dd>31,762 <span>(16,338 edited, 15,424 genuine)</span></dd>
  <dt>Kinds of edit</dt><dd>Typed over, pasted digits <span>(by hand and by code)</span></dd>
  <dt>Layouts</dt><dd>ABA, ACLEDA, WING</dd>
</dl>"""

LIMITS_HTML = """
<ul class="ui-lims">
  <li>Most real receipts came from our own team, so accuracy on other people's receipts may be lower.</li>
  <li>Cannot catch a perfect edit, with the same font, colour and sharpness as the original.</li>
  <li>Cannot read Khmer. It checks the pixels of a Khmer name or date, but not the text or the labels.</li>
  <li>Cannot catch a receipt made from scratch, or a real receipt sent twice. The used-before warning
    covers the second case.</li>
  <li>Works only for the three layouts it was trained on. If a bank changes its font, the model needs
    new training.</li>
  <li>A shrunk or forwarded screenshot loses editing traces, most of all on WING receipts. A picture less
    than 700 pixels wide is always Please check.</li>
</ul>"""


st.title("Model")
ui.lead("How well the edit detector works on test receipts, and how the cut-off balances catching "
        "fakes against false alarms.")

CUT = config.RECEIPT_CUTOFF

try:
    results = metrics.load_metrics()
except metrics.MetricsError as err:
    ui.render(ui.alert("info", f"<strong>No test results yet.</strong> {ui.code_spans(str(err))}"))
else:
    receipt = metrics.level_summary(results, "receipt")
    field = metrics.level_summary(results, "field")
    ui.render(ui.tiles([
        ("Edited receipts caught", pct(receipt["recall"]), "Recall, receipt level"),
        ("Genuine receipts flagged", pct(receipt["false_alarm_rate"]), "False alarm rate, receipt level"),
        ("ROC-AUC, receipts", num(receipt["roc_auc"]), "1.0 is perfect, 0.5 is guessing"),
        ("ROC-AUC, fields", num(field["roc_auc"]), "Each field scored on its own"),
    ]))
    for note in results.get("notes", []):
        ui.caption(note)
    if results.get("weak_point"):
        ui.render(ui.alert("warn", f"<strong>Weak point.</strong> {ui.esc(results['weak_point'])}"))
ui.caption(f"Cut-off in use: {CUT:.2f}, chosen on 41 real and 26 hand-edited receipts.")

ui.render('<hr class="ui-rule">')
st.subheader("Cut-off trade-off")
ui.render('<p class="ui-lead" style="margin-top:0">A receipt is marked Edited when its highest field '
          'score reaches the cut-off. A lower cut-off catches more edited receipts but also flags more '
          f'genuine ones. We chose {CUT:.2f} on 41 real and 26 hand-edited receipts.</p>')

try:
    table = metrics.load_cutoff_table()
except metrics.MetricsError as err:
    ui.render(ui.alert("info", f"<strong>No trade-off table yet.</strong> {ui.code_spans(str(err))}"))
else:
    low, high = float(table["cutoff"].min()), float(table["cutoff"].max())
    chosen = round(min(max(CUT, low), high), 2)
    st.session_state.setdefault("cut", chosen)

    def reset_cut() -> None:
        st.session_state["cut"] = chosen

    cut = st.slider("Receipt cut-off", min_value=round(low, 2), max_value=round(high, 2), step=0.01,
                    key="cut", format="%.2f")
    recall, false_alarm = metrics.rates_at(table, cut)
    flagged, missed = round(false_alarm * 100), 100 - round(recall * 100)
    sentence = (f"On receipts like the ones in our test: out of 100 genuine ones, {about(flagged)} would be "
                f"flagged for a second look. Out of 100 edited ones, {about(missed)} would get through.")
    is_chosen = abs(cut - chosen) < 0.005
    ui.render(f"""
        <div class="ui-readout">
          <div class="ui-ro"><span class="v"><i class="ui-key k1"></i>{recall:.0%}</span>
            <span class="l">of edited receipts caught</span></div>
          <div class="ui-ro"><span class="v"><i class="ui-key k2"></i>{pct(false_alarm, 0 if false_alarm >= 0.01 else 1)}</span>
            <span class="l">of genuine receipts flagged</span></div>
          <div class="ui-ro-side">{ui.esc(sentence)}
            {"<br>" + ui.chip("primary", "Chosen cut-off") if is_chosen else ""}</div>
        </div>""")
    if not is_chosen:
        st.button(f"Back to the chosen cut-off ({chosen:.2f})", on_click=reset_cut)
    ui.render(f'<div class="ui-legend"><span><i class="ui-key k1"></i>{CAUGHT} (recall)</span>'
              f'<span><i class="ui-key k2"></i>{FLAGGED} (false alarms)</span></div>')
    st.altair_chart(trade_off_chart(table, cut, recall, false_alarm), theme=None, width="stretch")
    with st.expander("Show as a table"):
        shown = pd.DataFrame({
            "Cut-off": table["cutoff"],
            CAUGHT: table["recall"] * 100,
            FLAGGED: table["false_alarm_rate"] * 100,
        })
        if "precision" in table:
            shown["Precision"] = table["precision"] * 100
        st.dataframe(shown, hide_index=True, column_config={
            "Cut-off": st.column_config.NumberColumn(format="%.2f"),
            CAUGHT: st.column_config.NumberColumn(format="%.1f%%"),
            FLAGGED: st.column_config.NumberColumn(format="%.1f%%"),
            "Precision": st.column_config.NumberColumn(format="%.1f%%"),
        })
    ui.caption(f"Moving the slider only explores the trade-off. The Verify page always uses {CUT:.2f}.")

ui.render('<hr class="ui-rule">')
st.subheader("How it works")
ui.render(STEPS_HTML)

ui.render('<hr class="ui-rule">')
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Training data")
    ui.render(DATA_HTML)
with right:
    st.subheader("Limitations")
    ui.render(LIMITS_HTML)
ui.render(ui.alert("neutral", "A helper for shop staff, not a final judge. When a receipt is flagged, "
                              "check the payment another way, for example in your bank app's notifications."))
