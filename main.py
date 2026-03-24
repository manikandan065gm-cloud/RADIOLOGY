"""
main.py - FastAPI backend - CPU-optimised version
Uses relative-style imports compatible with both module and direct execution.
"""

import io
import json
import logging
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

# Ensure the project root is on sys.path so imports always work
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Radiology AI Report Generation System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_report_store: dict = {}
_models_loaded = False
_slm_model = None
_slm_tokenizer = None
ENABLE_VISION_CAPTION = os.getenv("ENABLE_VISION_CAPTION", "false").lower() == "true"
_vision_model = None
_vision_processor = None


def _ensure_models_loaded():
    global _models_loaded, _slm_model, _slm_tokenizer, _vision_model, _vision_processor
    if _models_loaded:
        return

    logger.info("Loading models...")

    # Use importlib to avoid module path issues
    import importlib.util

    def load_module(name, filepath):
        spec = importlib.util.spec_from_file_location(name, filepath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    backend_dir = Path(__file__).resolve().parent
    ml = load_module("backend.model_loader", backend_dir / "model_loader.py")

    _slm_model, _slm_tokenizer = ml.load_slm()

    if ENABLE_VISION_CAPTION:
        _vision_model, _vision_processor = ml.load_vision_encoder()

    _models_loaded = True
    logger.info("All models loaded successfully.")


@app.on_event("startup")
async def startup_event():
    logger.info("Startup: loading models...")
    try:
        logger.info("Loading AI models...")
        _ensure_models_loaded()
    except Exception as exc:
        logger.error(f"Model loading failed on startup: {exc}")


@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "models_loaded": _models_loaded,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/api/models", tags=["System"])
def list_models():
    import torch
    return {
        "slm_model": os.getenv("SLM_MODEL_ID", "microsoft/phi-2"),
        "vision_caption_enabled": ENABLE_VISION_CAPTION,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "models_loaded": _models_loaded,
    }


@app.post("/api/generate-report", tags=["Report"])
async def generate_report(
    image: UploadFile = File(...),
    patient_age: int = Form(...),
    patient_gender: str = Form(...),
    symptoms: str = Form(...),
    clinical_history: str = Form(...),
    modality: str = Form(...),
    body_region: str = Form(...),
    view: Optional[str] = Form(""),
):
    import importlib.util

    def load_module(name, filepath):
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, filepath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    backend_dir = Path(__file__).resolve().parent

    # 1. Read image
    file_bytes = await image.read()
    filename = image.filename or "upload.jpg"
    logger.info(f"Received image: {filename} ({len(file_bytes)/1024:.1f} KB)")

    # 2. Preprocess
    try:
        pp = load_module("backend.preprocessing", backend_dir / "preprocessing.py")
        preprocessor = pp.RadiologyPreprocessor(
            modality=modality.lower(), body_region=body_region.lower()
        )
        pil_image = preprocessor.preprocess_pil(file_bytes, filename)
    except Exception as exc:
        logger.error(f"Preprocessing error: {exc}")
        raise HTTPException(status_code=422, detail=f"Image preprocessing failed: {exc}")

    # 3. Load models
    try:
        _ensure_models_loaded()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model loading failed: {exc}")

    # 4. Image caption (form-based, fast)
    image_caption = (
        f"{modality} scan of the {body_region} region. "
        f"Patient presents with {symptoms}."
    )
    if ENABLE_VISION_CAPTION and _vision_model is not None:
        try:
            ml = load_module("backend.model_loader", backend_dir / "model_loader.py")
            _, image_caption = ml.extract_visual_features(pil_image, _vision_model, _vision_processor)
        except Exception as exc:
            logger.warning(f"Caption failed: {exc}")

    # 5. Generate report
    try:
        rg = load_module("backend.report_generator", backend_dir / "report_generator.py")
        patient = rg.PatientInfo(
            age=patient_age, gender=patient_gender,
            symptoms=symptoms, clinical_history=clinical_history,
        )
        imaging = rg.ImagingInfo(modality=modality, body_region=body_region, view=view or "")
        logger.info("Generating report...")
        generator = rg.ReportGenerator(slm_model=_slm_model, slm_tokenizer=_slm_tokenizer)
        report = generator.generate(patient=patient, imaging=imaging, image_caption=image_caption)
        logger.info(f"Report generated in {report.generation_time_seconds:.1f}s")
    except Exception as exc:
        logger.error(f"Report generation error: {exc}")
        raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}")

    # 6. Validate
    vm = load_module("backend.validation_module", backend_dir / "validation_module.py")
    validation = vm.validate_report(report)
    report.confidence_score = validation.confidence_score

    # 7. Medical coding (UMLS / ICD-10 / SNOMED)
    mc = load_module("backend.medical_coding", backend_dir / "medical_coding.py")
    coding_result = mc.extract_medical_codes(
        report_text=report.raw_text,
        sections={
            "findings": report.findings,
            "impression": report.impression,
            "recommendations": report.recommendations,
        }
    )

    # 8. Store and return
    report_id = str(uuid.uuid4())
    payload = {
        "report_id": report_id,
        "timestamp": datetime.utcnow().isoformat(),
        "patient": {
            "age": patient_age, "gender": patient_gender,
            "symptoms": symptoms, "clinical_history": clinical_history,
        },
        "imaging": {"modality": modality, "body_region": body_region, "view": view},
        "report": report.to_dict(),
        "report_text": report.to_text(),
        "validation": validation.to_dict(),
        "medical_coding": coding_result.to_dict(),
    }
    _report_store[report_id] = payload
    logger.info(
        f"Report stored: {report_id[:8]} | "
        f"confidence: {report.confidence_score:.2f} | "
        f"codes found: {len(coding_result.codes)} | "
        f"primary: {coding_result.primary_diagnosis_label}"
    )
    return JSONResponse(content=payload)


@app.get("/api/report/{report_id}", tags=["Report"])
def get_report(report_id: str):
    if report_id not in _report_store:
        raise HTTPException(status_code=404, detail="Report not found.")
    return JSONResponse(content=_report_store[report_id])


@app.get("/api/export/json/{report_id}", tags=["Export"])
def export_json(report_id: str):
    if report_id not in _report_store:
        raise HTTPException(status_code=404, detail="Report not found.")
    json_bytes = json.dumps(_report_store[report_id], indent=2).encode("utf-8")
    return Response(
        content=json_bytes, media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="report_{report_id[:8]}.json"'},
    )


@app.get("/api/export/pdf/{report_id}", tags=["Export"])
def export_pdf(report_id: str):
    if report_id not in _report_store:
        raise HTTPException(status_code=404, detail="Report not found.")
    try:
        pdf_bytes = _generate_pdf(_report_store[report_id])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {exc}")
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="report_{report_id[:8]}.pdf"'},
    )


def _generate_pdf(payload: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate,
                                     Spacer, Table, TableStyle)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2.5*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    BLUE = colors.HexColor("#1a4a8a")
    LIGHT = colors.HexColor("#e8f0fb")

    story = []
    story.append(Paragraph("RADIOLOGY REPORT",
        ParagraphStyle("T", parent=styles["Title"], textColor=BLUE,
                       fontSize=20, spaceAfter=4, fontName="Helvetica-Bold")))
    report = payload.get("report", {})
    patient = payload.get("patient", {})
    imaging = payload.get("imaging", {})
    validation = payload.get("validation", {})
    report_id = payload.get("report_id", "N/A")
    timestamp = payload.get("timestamp", "")

    story.append(Paragraph(
        f"AI-Generated Report  |  {timestamp[:10]}  |  ID: {report_id[:8]}",
        ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#555"),
                       fontSize=10, spaceAfter=12, alignment=TA_CENTER)))
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE))
    story.append(Spacer(1, 0.4*cm))

    tbl = Table([
        ["Patient Age", str(patient.get("age","—")), "Modality", imaging.get("modality","—")],
        ["Gender", str(patient.get("gender","—")), "Body Region", imaging.get("body_region","—")],
        ["Symptoms", str(patient.get("symptoms","—")), "View", str(imaging.get("view","—") or "—")],
    ], colWidths=[3.5*cm, 6*cm, 3.5*cm, 4*cm])
    tbl.setStyle(TableStyle([
        ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
        ("FONTNAME",(2,0),(2,-1),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),9),
        ("BACKGROUND",(0,0),(-1,0),LIGHT),
        ("BACKGROUND",(0,2),(-1,2),LIGHT),
        ("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#cccccc")),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),5),
        ("BOTTOMPADDING",(0,0),(-1,-1),5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#aaa")))

    hdr = ParagraphStyle("H", parent=styles["Heading2"], textColor=BLUE,
                          fontSize=11, fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=4)
    body = ParagraphStyle("B", parent=styles["Normal"], fontSize=10,
                           leading=15, spaceAfter=6, alignment=TA_JUSTIFY)

    for header, key in [
        ("Examination Details", "examination_details"),
        ("Clinical Information", "clinical_information"),
        ("Findings", "findings"),
        ("Impression", "impression"),
        ("Recommendations", "recommendations"),
    ]:
        story.append(Paragraph(header.upper(), hdr))
        story.append(Paragraph(str(report.get(key, "—") or "—"), body))

    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width="100%", thickness=1, color=BLUE))
    confidence = validation.get("confidence_score", 0)
    story.append(Paragraph(
        f"CONFIDENCE SCORE: {confidence:.2f} / 1.00",
        ParagraphStyle("C", parent=styles["Normal"], fontSize=12,
                       fontName="Helvetica-Bold", textColor=BLUE,
                       alignment=TA_CENTER, spaceBefore=10)))

    for issue in validation.get("issues", []):
        story.append(Paragraph(f"• [Issue] {issue}", body))
    for warn in validation.get("warnings", []):
        story.append(Paragraph(f"• [Warning] {warn}", body))

    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#aaa")))
    story.append(Paragraph(
        "This report was generated by an AI system. "
        "Clinical correlation by a licensed radiologist is required.",
        ParagraphStyle("D", parent=styles["Normal"], fontSize=8,
                       textColor=colors.HexColor("#888"),
                       alignment=TA_CENTER, spaceBefore=6)))
    doc.build(story)
    return buffer.getvalue()
