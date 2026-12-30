"""Every page runs without errors, using Streamlit's built-in app tester."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core import db
from tests.conftest import ROOT, write_results

APP = str(ROOT / "app.py")


def page_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def open_page(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    return at


def test_verify_page_shows_setup_steps_when_model_is_missing(app_dir: Path) -> None:
    at = open_page()
    assert not at.exception
    assert at.title[0].value == "Verify a receipt"
    text = page_text(at)
    assert "Setup needed" in text and ("rgb.pt" in text or "PyTorch" in text)
    assert "metrics.json" not in text  # only the model file is needed to check receipts
    assert "A score for each field" in text


def test_history_page_empty(app_dir: Path) -> None:
    at = open_page("pages/1_History.py")
    assert not at.exception
    assert "No checks yet" in page_text(at)


def test_history_page_lists_checks_and_repeats(app_dir: Path) -> None:
    db.save_check(image_sha256="a" * 64, trx_id="100 200", amount="25.00 USD", date_text="17 Nov 2026",
                  bank_layout="ABA", result="EDITED", field_scores={"amount": 0.91},
                  checked_at=datetime(2026, 11, 12, 10, 5))
    db.save_check(image_sha256="b" * 64, trx_id="100200", amount="25.00 USD", date_text="17 Nov 2026",
                  bank_layout="ABA", result="GENUINE", field_scores={"amount": 0.1},
                  checked_at=datetime(2026, 11, 13, 9, 0))
    at = open_page("pages/1_History.py")
    assert not at.exception
    text = page_text(at)
    assert "#1" in text and "#2" in text and "Same as #1" in text

    at.selectbox(key="h_result").set_value("Edited").run()
    text = page_text(at)
    assert "#1" in text and "Same as #1" not in text


def test_history_page_shows_please_check(app_dir: Path) -> None:
    db.save_check(image_sha256="a" * 64, trx_id="111", amount="5.00 USD", date_text=None, bank_layout="ABA",
                  result="GENUINE", field_scores={"amount": 0.1, "name_top": 0.0}, warnings=["circle and name"])
    at = open_page("pages/1_History.py")
    at.selectbox(key="h_result").set_value("Please check").run()
    assert not at.exception
    text = page_text(at)
    assert "Please check" in text and "circle and name" in text and "Name at the top" in text


def test_history_page_deletes_a_check(app_dir: Path) -> None:
    for sha, trx in (("a", "111"), ("b", "222")):
        db.save_check(image_sha256=sha * 64, trx_id=trx, amount="5.00 USD", date_text=None,
                      bank_layout="ABA", result="GENUINE", field_scores={"amount": 0.1})
    at = open_page("pages/1_History.py")
    at.selectbox(key="h_delete_pick").set_value(1).run()
    assert at.button(key="h_delete").disabled  # must tick the box first
    at.checkbox(key="h_delete_sure").check().run()
    at.button(key="h_delete").click().run()
    assert not at.exception
    assert [c.id for c in db.list_checks()] == [2]


def test_model_page_without_results(app_dir: Path) -> None:
    at = open_page("pages/2_Model.py")
    assert not at.exception
    text = page_text(at)
    assert "No test results yet" in text and "No trade-off table yet" in text
    assert "Cut-off in use: 0.58" in text


def test_model_page_with_results(app_dir: Path) -> None:
    write_results(app_dir)  # its 0.42 cut-off must be ignored: the app uses config.RECEIPT_CUTOFF
    at = open_page("pages/2_Model.py")
    assert not at.exception
    assert at.slider(key="cut").value == 0.58
    assert "87.1%" in page_text(at) and "Chosen cut-off" in page_text(at)
    assert "Tested on 10 receipts." in page_text(at)
    assert "Misses edits in &lt; 5 px text." in page_text(at)  # text from the file is escaped

    at.slider(key="cut").set_value(0.8).run()
    assert not at.exception
    assert "Chosen cut-off" not in page_text(at)
    assert any("Back to the chosen cut-off" in b.label for b in at.button)
