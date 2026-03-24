"""
report_generator.py - Fixed for Phi-2 output format
Phi-2 tends to continue text rather than follow strict headers.
This version uses a more Phi-2 friendly prompt and robust parser.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class PatientInfo:
    age: int
    gender: str
    symptoms: str
    clinical_history: str


@dataclass
class ImagingInfo:
    modality: str
    body_region: str
    view: str = ""


@dataclass
class RadiologyReport:
    examination_details: str = ""
    clinical_information: str = ""
    findings: str = ""
    impression: str = ""
    recommendations: str = ""
    confidence_score: float = 0.0
    generation_time_seconds: float = 0.0
    raw_text: str = ""
    image_caption: str = ""

    def to_dict(self) -> dict:
        return {
            "examination_details": self.examination_details,
            "clinical_information": self.clinical_information,
            "findings": self.findings,
            "impression": self.impression,
            "recommendations": self.recommendations,
            "confidence_score": self.confidence_score,
            "generation_time_seconds": self.generation_time_seconds,
            "image_caption": self.image_caption,
        }

    def to_text(self) -> str:
        return f"""RADIOLOGY REPORT
{'='*60}

EXAMINATION DETAILS:
{self.examination_details}

CLINICAL INFORMATION:
{self.clinical_information}

FINDINGS:
{self.findings}

IMPRESSION:
{self.impression}

RECOMMENDATIONS:
{self.recommendations}

CONFIDENCE SCORE: {self.confidence_score:.2f}

{'='*60}
END OF REPORT
"""


# Modality-specific clinical context hints for the prompt
MODALITY_CONTEXT = {
    "x-ray": "plain radiograph",
    "xray":  "plain radiograph",
    "ct":    "computed tomography scan with cross-sectional imaging",
    "mri":   "magnetic resonance imaging with soft tissue characterisation",
    "ultrasound": "real-time ultrasound examination",
    "pet":   "positron emission tomography showing metabolic activity",
    "mammography": "mammographic examination of breast tissue",
    "fluoroscopy": "real-time fluoroscopic examination",
    "angiography": "vascular angiographic study",
    "nuclear medicine": "nuclear medicine scintigraphy",
    "spect": "single-photon emission computed tomography",
    "dexa":  "dual-energy X-ray absorptiometry for bone density",
}

REGION_CLINICAL_FOCUS = {
    "chest":    "lung fields, cardiac silhouette, mediastinum, pleural spaces, bony thorax",
    "brain":    "brain parenchyma, ventricles, sulci, gyri, posterior fossa, midline structures",
    "abdomen":  "liver, spleen, kidneys, bowel loops, vascular structures, peritoneal spaces",
    "pelvis":   "pelvic organs, iliac bones, hip joints, sacrum, bladder",
    "spine":    "vertebral bodies, disc spaces, spinal canal, neural foramina, paraspinal tissues",
    "knee":     "femoral and tibial condyles, patella, joint space, menisci, ligamentous structures",
    "hip":      "femoral head, acetabulum, joint space, greater trochanter, surrounding soft tissues",
    "shoulder": "glenohumeral joint, acromioclavicular joint, rotator cuff, humeral head",
    "neck":     "cervical spine, soft tissues, thyroid, vascular structures, lymph nodes",
    "cardiac":  "cardiac chambers, great vessels, coronary arteries, pericardium, myocardium",
    "breast":   "breast parenchyma, fibroglandular tissue, skin, axillary region",
    "liver":    "hepatic parenchyma, biliary system, portal vasculature, hepatic veins",
    "kidney":   "renal cortex, medulla, collecting system, perinephric space",
    "thyroid":  "thyroid lobes, isthmus, echogenicity, vascularity, lymph nodes",
    "hand":     "metacarpals, phalanges, carpal bones, joint spaces, soft tissues",
    "wrist":    "carpal bones, distal radius, ulna, joint spaces, soft tissues",
    "foot":     "metatarsals, phalanges, tarsal bones, joint spaces, soft tissues",
    "ankle":    "tibiotalar joint, fibula, calcaneus, talus, soft tissue structures",
    "skull":    "calvarium, orbital walls, paranasal sinuses, mastoid air cells",
    "prostate": "peripheral zone, central zone, transition zone, seminal vesicles",
    "obstetric":"fetal anatomy, placenta, amniotic fluid, uterus, cervix",
    "vascular": "vessel lumen, wall thickness, flow characteristics, collateral vessels",
}

def build_radiology_prompt(patient: PatientInfo, imaging: ImagingInfo, image_caption: str) -> str:
    view_str = f", {imaging.view} view" if imaging.view else ""
    modality_lower = imaging.modality.lower().replace("-","").replace(" ","")
    modality_desc = MODALITY_CONTEXT.get(
        imaging.modality.lower(),
        imaging.modality
    )
    region_focus = REGION_CLINICAL_FOCUS.get(
        imaging.body_region.lower(),
        f"{imaging.body_region} anatomy and pathology"
    )
    """
    Phi-2 works best with Instruct/QA style prompts.
    We use a fill-in-the-blank style that forces structured output.
    """
    view_str = f", {imaging.view} view" if imaging.view else ""

    prompt = f"""You are a board-certified radiologist. Write a concise structured radiology report.

PATIENT: {patient.age}-year-old {patient.gender}
STUDY: {imaging.modality} {imaging.body_region}{view_str}
CLINICAL INDICATION: {patient.symptoms}
HISTORY: {patient.clinical_history}
KEY STRUCTURES TO EVALUATE: {region_focus}

Instructions:
- Write exactly 3 sections: FINDINGS, IMPRESSION, RECOMMENDATIONS
- Each section: 2-3 complete sentences using standard radiology terminology
- FINDINGS: describe what is visible (bones, soft tissues, hardware, pathology)
- IMPRESSION: start with "The findings are consistent with..." or "There is evidence of..."
- RECOMMENDATIONS: start with "Clinical correlation is recommended..."
- Do NOT add any other text, headers, or labels outside these 3 sections

FINDINGS: The {imaging.body_region} demonstrates"""

    return prompt


class ReportGenerator:
    MAX_NEW_TOKENS = 512
    TEMPERATURE = 0.4
    TOP_P = 0.9
    REPETITION_PENALTY = 1.2

    def __init__(self, slm_model=None, slm_tokenizer=None):
        self.model = slm_model
        self.tokenizer = slm_tokenizer
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def generate(self, patient: PatientInfo, imaging: ImagingInfo,
                 image_caption: str = "", visual_features=None) -> RadiologyReport:

        prompt = build_radiology_prompt(patient, imaging, image_caption)
        logger.info("Running inference...")

        start = time.time()
        raw_text = self._run_inference(prompt)
        elapsed = time.time() - start

        logger.info(f"Raw model output (first 300 chars): {raw_text[:300]}")

        report = self._parse_sections(raw_text, patient, imaging)
        report.raw_text = raw_text
        report.image_caption = image_caption
        report.generation_time_seconds = round(elapsed, 2)

        return report

    def _run_inference(self, prompt: str) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=800,
            padding=False,
        ).to(self._device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.MAX_NEW_TOKENS,
                temperature=self.TEMPERATURE,
                top_p=self.TOP_P,
                repetition_penalty=self.REPETITION_PENALTY,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only newly generated tokens
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _parse_sections(self, text: str, patient: PatientInfo, imaging: ImagingInfo) -> RadiologyReport:
        """
        Robust parser that handles multiple Phi-2 output styles.
        Tries multiple patterns before falling back to intelligent extraction.
        """
        report = RadiologyReport()

        # Pre-fill known sections from prompt context
        view_str = f", {imaging.view} view" if imaging.view else ""
        report.examination_details = (
            f"{imaging.modality} examination of the {imaging.body_region}{view_str} was performed."
        )
        report.clinical_information = (
            f"{patient.age}-year-old {patient.gender} presenting with {patient.symptoms}. "
            f"History: {patient.clinical_history}."
        )

        # Prompt ends with "FINDINGS: The {region} demonstrates"
        # so prepend that to reconstruct full findings section
        full_text = f"FINDINGS: The {imaging.body_region} demonstrates " + text

        # Pattern 1: Standard ALL CAPS headers with colon
        patterns_v1 = {
            "findings":         r"FINDINGS\s*:\s*(.*?)(?=\nIMPRESSION|\nRECOMMENDATION|\nCONCLUSION|\nEND OF|$)",
            "impression":       r"(?:IMPRESSION|CONCLUSION|DIAGNOSIS)\s*:\s*(.*?)(?=\nRECOMMENDATION|\nEND OF|$)",
            "recommendations":  r"RECOMMENDATIONS?\s*:\s*(.*?)(?=\nCONFIDENCE|\nEND OF|\n\n\n|$)",
        }

        # Pattern 2: Title case headers
        patterns_v2 = {
            "findings":         r"(?:Findings|findings)\s*:\s*(.*?)(?=\n(?:Impression|Recommendation|Conclusion)|$)",
            "impression":       r"(?:Impression|impression|Conclusion|conclusion)\s*:\s*(.*?)(?=\n(?:Recommendation)|$)",
            "recommendations":  r"(?:Recommendation|recommendation)s?\s*:\s*(.*?)(?=\n\n|$)",
        }

        for patterns in [patterns_v1, patterns_v2]:
            for field_name, pattern in patterns.items():
                if getattr(report, field_name):
                    continue  # already filled
                match = re.search(pattern, full_text, re.DOTALL | re.IGNORECASE)
                if match:
                    content = match.group(1).strip()
                    content = re.sub(r'\s{2,}', ' ', content).strip()
                    content = content.strip('- \n')
                    if len(content) > 10:
                        setattr(report, field_name, content)

        # Fallback: If findings still empty, use the beginning of the raw output
        if not report.findings or len(report.findings) < 10:
            # Take first substantial paragraph as findings
            paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 20]
            if paragraphs:
                report.findings = paragraphs[0]
                logger.info(f"Used fallback paragraph for findings: {report.findings[:80]}")

        # Fallback: If impression empty, look for diagnostic language in the text
        if not report.impression or len(report.impression) < 10:
            impression_indicators = [
                r'(?:suggest|consistent with|indicat|appear|likely|possible|probable|represent).*?[.!]',
                r'(?:No evidence|Normal|Unremarkable).*?[.!]',
            ]
            for pattern in impression_indicators:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    report.impression = match.group(0).strip()
                    break

            if not report.impression:
                # Generate a reasonable impression from findings
                if report.findings:
                    report.impression = (
                        f"Based on the imaging findings in this {patient.age}-year-old "
                        f"{patient.gender} with {patient.symptoms}, clinical correlation "
                        f"is recommended."
                    )

        # Fallback: recommendations
        if not report.recommendations or len(report.recommendations) < 10:
            rec_indicators = [
                r'(?:recommend|suggest|advise|follow.up|correlation|further|additional).*?[.!]',
            ]
            for pattern in rec_indicators:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    report.recommendations = match.group(0).strip()
                    break

            if not report.recommendations:
                report.recommendations = (
                    "Clinical correlation is recommended. "
                    "Follow-up imaging may be considered based on clinical findings."
                )

        logger.info(f"Parsed — findings: {len(report.findings)} chars, "
                    f"impression: {len(report.impression)} chars, "
                    f"recommendations: {len(report.recommendations)} chars")
        return report
