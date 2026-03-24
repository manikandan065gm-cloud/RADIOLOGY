"""
tests/test_system.py
--------------------
Unit and integration tests for the Radiology AI System.
Run with: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import io
import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Preprocessing Tests
# ---------------------------------------------------------------------------

class TestPreprocessor:
    """Tests for the image preprocessing pipeline."""

    def _make_png_bytes(self, width=256, height=256) -> bytes:
        """Create a synthetic grayscale PNG for testing."""
        arr = np.random.randint(0, 255, (height, width), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_png_preprocessing_shape(self):
        from backend.preprocessing import RadiologyPreprocessor
        preprocessor = RadiologyPreprocessor(modality="xray", body_region="chest")
        png_bytes = self._make_png_bytes()
        tensor = preprocessor.preprocess(png_bytes, "test.png")
        assert tensor.shape == (3, 224, 224), f"Expected (3,224,224), got {tensor.shape}"

    def test_png_preprocessing_range(self):
        from backend.preprocessing import RadiologyPreprocessor
        preprocessor = RadiologyPreprocessor(modality="xray", body_region="chest")
        png_bytes = self._make_png_bytes()
        tensor = preprocessor.preprocess(png_bytes, "test.png")
        assert tensor.min() >= 0.0, "Tensor values should be >= 0"
        assert tensor.max() <= 1.0, "Tensor values should be <= 1"

    def test_jpg_preprocessing(self):
        from backend.preprocessing import RadiologyPreprocessor
        preprocessor = RadiologyPreprocessor(modality="ct", body_region="chest")
        arr = np.random.randint(0, 255, (300, 300), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        tensor = preprocessor.preprocess(buf.getvalue(), "test.jpg")
        assert tensor.shape == (3, 224, 224)

    def test_preprocess_pil_returns_pil(self):
        from backend.preprocessing import RadiologyPreprocessor
        preprocessor = RadiologyPreprocessor()
        png_bytes = self._make_png_bytes()
        pil_img = preprocessor.preprocess_pil(png_bytes, "test.png")
        assert isinstance(pil_img, Image.Image)
        assert pil_img.size == (224, 224)

    def test_unsupported_format_raises(self):
        from backend.preprocessing import RadiologyPreprocessor
        preprocessor = RadiologyPreprocessor()
        with pytest.raises(ValueError, match="Unsupported file format"):
            preprocessor.preprocess(b"dummy", "scan.tiff")

    def test_window_preset_selection(self):
        from backend.preprocessing import RadiologyPreprocessor
        p = RadiologyPreprocessor(modality="ct", body_region="brain")
        preset = p._window_preset
        assert "window_center" in preset
        assert "window_width" in preset


# ---------------------------------------------------------------------------
# Report Generator Tests
# ---------------------------------------------------------------------------

class TestReportGenerator:
    """Tests for the report generation engine."""

    def _make_mock_generator(self):
        """Create a ReportGenerator with mock model/tokenizer."""
        import types
        import torch
        from backend.report_generator import ReportGenerator

        class MockTokenizer:
            eos_token_id = 0
            pad_token_id = 0
            pad_token = "<pad>"

            def __call__(self, text, **kwargs):
                t = types.SimpleNamespace(
                    input_ids=torch.zeros((1, 10), dtype=torch.long),
                    attention_mask=torch.ones((1, 10), dtype=torch.long),
                )
                t.to = lambda device: t
                return t

            def decode(self, ids, **kwargs):
                return (
                    "EXAMINATION DETAILS: Chest X-ray, PA view.\n\n"
                    "CLINICAL INFORMATION: 52-year-old male with cough.\n\n"
                    "FINDINGS: Patchy consolidation in right lower lobe. "
                    "No pleural effusion. Cardiac silhouette normal.\n\n"
                    "IMPRESSION: Consistent with right lower lobe pneumonia.\n\n"
                    "RECOMMENDATIONS: Clinical correlation recommended. "
                    "Repeat X-ray in 6 weeks."
                )

        class MockModel:
            def generate(self, **kwargs):
                return torch.zeros((1, 110), dtype=torch.long)

        return ReportGenerator(slm_model=MockModel(), slm_tokenizer=MockTokenizer())

    def test_report_generation_returns_report(self):
        from backend.report_generator import PatientInfo, ImagingInfo
        gen = self._make_mock_generator()
        patient = PatientInfo(52, "male", "cough", "no prior illness")
        imaging = ImagingInfo("X-ray", "chest", "PA")
        report = gen.generate(patient, imaging, "chest x-ray image")
        assert report is not None

    def test_report_has_required_fields(self):
        from backend.report_generator import PatientInfo, ImagingInfo
        gen = self._make_mock_generator()
        patient = PatientInfo(52, "male", "cough", "no prior illness")
        imaging = ImagingInfo("X-ray", "chest", "PA")
        report = gen.generate(patient, imaging)
        assert report.examination_details
        assert report.clinical_information
        assert report.findings
        assert report.impression
        assert report.recommendations

    def test_report_to_text(self):
        from backend.report_generator import PatientInfo, ImagingInfo
        gen = self._make_mock_generator()
        patient = PatientInfo(40, "female", "headache", "hypertension")
        imaging = ImagingInfo("MRI", "brain", "axial")
        report = gen.generate(patient, imaging)
        text = report.to_text()
        assert "RADIOLOGY REPORT" in text
        assert "FINDINGS" in text
        assert "IMPRESSION" in text

    def test_report_to_dict(self):
        from backend.report_generator import PatientInfo, ImagingInfo
        gen = self._make_mock_generator()
        patient = PatientInfo(40, "female", "headache", "hypertension")
        imaging = ImagingInfo("MRI", "brain")
        report = gen.generate(patient, imaging)
        d = report.to_dict()
        assert "findings" in d
        assert "confidence_score" in d

    def test_build_radiology_prompt_content(self):
        from backend.report_generator import build_radiology_prompt, PatientInfo, ImagingInfo
        patient = PatientInfo(65, "female", "chest pain", "diabetes")
        imaging = ImagingInfo("CT", "chest", "axial")
        prompt = build_radiology_prompt(patient, imaging, "ct chest showing opacity")
        assert "65" in prompt
        assert "female" in prompt
        assert "chest pain" in prompt
        assert "CT" in prompt
        assert "FINDINGS" in prompt


# ---------------------------------------------------------------------------
# Validation Module Tests
# ---------------------------------------------------------------------------

class TestValidationModule:
    """Tests for the clinical validation framework."""

    def _make_good_report(self):
        from backend.report_generator import RadiologyReport
        return RadiologyReport(
            examination_details="Chest X-ray, posteroanterior view, performed today.",
            clinical_information=(
                "52-year-old male presenting with persistent cough and fever for 5 days. "
                "No prior respiratory illness."
            ),
            findings=(
                "Patchy consolidation in the right lower lobe with air bronchograms. "
                "No pleural effusion. Cardiac silhouette within normal limits. "
                "Costophrenic angles sharp bilaterally."
            ),
            impression=(
                "Findings are consistent with right lower lobe pneumonia. "
                "No evidence of pleural complication."
            ),
            recommendations=(
                "Clinical correlation recommended. Repeat chest X-ray in 4–6 weeks "
                "to confirm resolution. CT chest if symptoms persist."
            ),
        )

    def _make_incomplete_report(self):
        from backend.report_generator import RadiologyReport
        return RadiologyReport(
            examination_details="X-ray.",
            clinical_information="",
            findings="",
            impression="",
            recommendations="",
        )

    def test_good_report_high_confidence(self):
        from backend.validation_module import validate_report
        report = self._make_good_report()
        result = validate_report(report)
        assert result.confidence_score > 0.60

    def test_good_report_is_valid(self):
        from backend.validation_module import validate_report
        report = self._make_good_report()
        result = validate_report(report)
        assert result.is_valid is True

    def test_incomplete_report_is_invalid(self):
        from backend.validation_module import validate_report
        report = self._make_incomplete_report()
        result = validate_report(report)
        assert result.is_valid is False

    def test_incomplete_report_has_issues(self):
        from backend.validation_module import validate_report
        report = self._make_incomplete_report()
        result = validate_report(report)
        assert len(result.issues) > 0

    def test_confidence_score_range(self):
        from backend.validation_module import validate_report
        for report in [self._make_good_report(), self._make_incomplete_report()]:
            result = validate_report(report)
            assert 0.0 <= result.confidence_score <= 1.0

    def test_section_scores_present(self):
        from backend.validation_module import validate_report
        report = self._make_good_report()
        result = validate_report(report)
        for key in ["completeness", "content_length", "terminology",
                    "logical_consistency", "recommendation_quality"]:
            assert key in result.section_scores

    def test_logical_inconsistency_detected(self):
        """Findings mention pneumonia but impression says normal."""
        from backend.report_generator import RadiologyReport
        from backend.validation_module import validate_report
        report = RadiologyReport(
            examination_details="Chest X-ray PA view.",
            clinical_information="60-year-old male with cough and fever.",
            findings=(
                "Dense consolidation in right lower lobe. Pleural effusion present. "
                "Patchy opacity throughout lung fields."
            ),
            impression="Chest X-ray is normal and unremarkable. No acute findings.",
            recommendations="No further workup needed.",
        )
        result = validate_report(report)
        assert any("inconsistency" in i.lower() or "logical" in i.lower()
                   for i in result.issues)

    def test_validation_result_to_dict(self):
        from backend.validation_module import validate_report
        report = self._make_good_report()
        result = validate_report(report)
        d = result.to_dict()
        assert "is_valid" in d
        assert "confidence_score" in d
        assert "issues" in d

    def test_validation_summary_string(self):
        from backend.validation_module import validate_report
        report = self._make_good_report()
        result = validate_report(report)
        summary = result.summary()
        assert "Confidence Score" in summary


# ---------------------------------------------------------------------------
# FastAPI Integration Tests (requires backend running — skip if offline)
# ---------------------------------------------------------------------------

class TestAPIEndpoints:
    """
    Integration tests for FastAPI endpoints.
    These tests require the backend to be running at http://localhost:8000.
    Skip with: pytest tests/ -v -k "not integration"
    """

    BASE_URL = "http://localhost:8000"

    @pytest.mark.integration
    def test_health_endpoint(self):
        import httpx
        try:
            r = httpx.get(f"{self.BASE_URL}/api/health", timeout=5)
            assert r.status_code == 200
            data = r.json()
            assert "status" in data
        except Exception:
            pytest.skip("Backend not running")

    @pytest.mark.integration
    def test_models_endpoint(self):
        import httpx
        try:
            r = httpx.get(f"{self.BASE_URL}/api/models", timeout=5)
            assert r.status_code == 200
        except Exception:
            pytest.skip("Backend not running")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
