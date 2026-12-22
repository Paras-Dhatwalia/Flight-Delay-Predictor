import json

import pytest

from tests.conftest import ARTIFACTS, ROOT

pytest.importorskip("streamlit")


def test_streamlit_prediction_runs():
    if not (ARTIFACTS / "pipeline.pkl").exists():
        pytest.skip("trained artifacts are not available")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select("9E")
    next(b for b in at.button if b.label == "Analyze Delay Risk").click()
    at.run()
    assert not at.exception and not at.error
    prob, threshold = (float(m.value.rstrip("%")) for m in at.metric)
    params = json.loads((ARTIFACTS / "params.json").read_text())
    assert 0 <= prob <= 100 and threshold == round(params["threshold"] * 100)
    assert not any("unavailable" in i.value for i in at.info)
    assert any("Weather isn't included" in i.value for i in at.info)
    assert any("driving this prediction" in m.value for m in at.markdown)
