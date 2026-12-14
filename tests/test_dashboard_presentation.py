from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from deployment.inference_pipeline import MODEL_LEADS
from ui.dashboard import _quality_band_label
from ui.ecg_image_loader import ImageInspection


def _render_digital_quality(analysis) -> None:
    import streamlit as st

    from ui.dashboard import _render_signal_quality

    st.session_state["ecg_image_processing"] = None
    _render_signal_quality(analysis)


def _render_image_quality(processing) -> None:
    import streamlit as st

    from ui.dashboard import _render_signal_quality

    st.session_state["ecg_image_processing"] = processing
    _render_signal_quality(None)


class DashboardPresentationTests(unittest.TestCase):
    def test_digital_reliability_labels_use_high_moderate_low_bands(self) -> None:
        self.assertEqual(_quality_band_label(0.75), "High")
        self.assertEqual(_quality_band_label(0.50), "Moderate")
        self.assertEqual(_quality_band_label(0.49), "Low")
        self.assertEqual(_quality_band_label(None), "Low")
        self.assertEqual(_quality_band_label(0.90, complete=False), "Incomplete")

    def test_digital_quality_page_shows_record_score_and_non_diagnostic_context(self) -> None:
        analysis = SimpleNamespace(
            reliability_score=0.82,
            lead_reliability=pd.DataFrame(
                {
                    "lead": MODEL_LEADS,
                    "normalized_lead_reliability_score": [0.82] * len(MODEL_LEADS),
                }
            ),
            lead_names=MODEL_LEADS,
            raw_signal=np.zeros((5000, len(MODEL_LEADS))),
            sampling_rate=500.0,
        )
        app = AppTest.from_function(
            _render_digital_quality,
            args=(analysis,),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertIn("High", [metric.value for metric in app.metric])
        self.assertIn("0.82 / 1.00", [metric.value for metric in app.metric])
        self.assertIn(
            "not diagnostic confidence",
            "\n".join(item.value for item in app.info).lower(),
        )

    def test_image_quality_page_never_displays_a_numerical_reliability_score(self) -> None:
        processing = SimpleNamespace(
            inspection=ImageInspection(
                identified_leads=(),
                paper_speed_mm_s=None,
                gain_mm_per_mv=None,
                calibration_confirmed=False,
                grid_detected=False,
                grid_spacing_pixels=(),
                warnings=(),
            ),
            reconstruction=SimpleNamespace(
                signal=None,
                reason="Incomplete 10-second 12-lead reconstruction.",
                warnings=(),
                lead_waveforms={"I": np.zeros(100)},
                lead_durations={"I": 3.5},
                lead_missing_segments={"I": ()},
            ),
        )
        app = AppTest.from_function(
            _render_image_quality,
            args=(processing,),
            default_timeout=30,
        ).run()

        self.assertFalse(app.exception, [item.message for item in app.exception])
        values = [metric.value for metric in app.metric]
        self.assertIn("Not reported", values)
        self.assertTrue(any("Limited" in value for value in values))
        self.assertFalse(any("/ 1.00" in value for value in values))
        self.assertIn(
            "no numerical image-confidence percentage is calculated",
            "\n".join(item.value for item in app.info).lower(),
        )


if __name__ == "__main__":
    unittest.main()
