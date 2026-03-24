"""
prepare_dataset.py
------------------
Downloads and prepares radiology report datasets for ALL modalities.

BEST DATASETS BY MODALITY:
  X-ray        → OpenI (7,470 reports, FREE, auto-download)
  X-ray        → MIMIC-CXR (227,835 reports, FREE, needs PhysioNet account)
  CT           → CT-RATE (25,692 chest CT, FREE, HuggingFace)
  MRI          → BraTS (brain MRI, FREE, needs registration)
  Ultrasound   → OpenECHO + synthetic (limited public data)
  PET          → TCIA (The Cancer Imaging Archive, FREE, needs account)
  Mammography  → CBIS-DDSM (2,620 cases, FREE, needs TCIA account)
  Multi-modal  → Radiology Objects in COntext - ROCO (81,000 mixed, FREE)
  All types    → Synthetic high-quality (built-in, always works)

Usage:
  python training/prepare_dataset.py --dataset openi
  python training/prepare_dataset.py --dataset ctrate
  python training/prepare_dataset.py --dataset roco
  python training/prepare_dataset.py --dataset synthetic
  python training/prepare_dataset.py --dataset all        ← recommended
  python training/prepare_dataset.py --dataset custom --file my_reports.csv
"""

import argparse
import json
import logging
import os
import random
import urllib.request
from pathlib import Path
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("training/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Prompt template — matches report_generator.py exactly
# ============================================================

def build_training_prompt(modality: str, body_region: str, age: str,
                           gender: str, symptoms: str, history: str,
                           findings: str, impression: str,
                           recommendations: str = "") -> dict:
    if not recommendations:
        recommendations = "Clinical correlation is recommended. Follow-up imaging as clinically indicated."

    body_region_lower = body_region.lower()
    instruction = (
        f"You are a board-certified radiologist. Write a concise structured radiology report.\n\n"
        f"PATIENT: {age}-year-old {gender}\n"
        f"STUDY: {modality} {body_region}\n"
        f"CLINICAL INDICATION: {symptoms}\n"
        f"HISTORY: {history}\n\n"
        f"Write exactly 3 sections: FINDINGS, IMPRESSION, RECOMMENDATIONS.\n\n"
        f"FINDINGS: The {body_region_lower} demonstrates"
    )
    response = (
        f" {findings}\n\n"
        f"IMPRESSION: {impression}\n\n"
        f"RECOMMENDATIONS: {recommendations}"
    )
    return {
        "instruction": instruction,
        "response": response,
        "full_text": instruction + response,
        "modality": modality,
        "body_region": body_region,
    }


# ============================================================
# 1. OpenI — Best FREE X-ray dataset (auto download)
# ============================================================

def download_openi() -> List[Dict]:
    """Indiana University chest X-ray — 7,470 reports. No signup needed."""
    extracted_dir = DATA_DIR / "openi_reports"

    if not extracted_dir.exists():
        url = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"
        local = DATA_DIR / "openi.tgz"
        logger.info("Downloading OpenI (~30MB)...")
        try:
            urllib.request.urlretrieve(url, local)
            import tarfile
            with tarfile.open(local, "r:gz") as t:
                t.extractall(DATA_DIR)
            logger.info("OpenI extracted.")
        except Exception as e:
            logger.warning(f"Direct download failed: {e} — trying HuggingFace...")
            return _openi_huggingface()

    return _parse_openi_xml(extracted_dir)


def _openi_huggingface() -> List[Dict]:
    try:
        from datasets import load_dataset
        ds = load_dataset("alkzar90/NIH-Chest-X-ray-dataset", split="train[:2000]",
                          trust_remote_code=True)
        samples = []
        for item in ds:
            f = str(item.get("finding", "") or "").strip()
            i = str(item.get("impression", "") or "").strip()
            if f and i and len(f) > 20:
                samples.append(build_training_prompt(
                    "X-ray", "Chest", "Adult", "Unknown",
                    "Chest imaging", "Clinical evaluation", f, i))
        logger.info(f"OpenI HuggingFace: {len(samples)} samples")
        return samples
    except Exception as e:
        logger.warning(f"HuggingFace fallback failed: {e}")
        return []


def _parse_openi_xml(xml_dir: Path) -> List[Dict]:
    import xml.etree.ElementTree as ET
    samples = []
    for xml_file in xml_dir.glob("**/*.xml"):
        try:
            root = ET.parse(xml_file).getroot()
            findings, impression = "", ""
            for ab in root.findall(".//AbstractText"):
                label = ab.get("Label", "").upper()
                text = (ab.text or "").strip()
                if label == "FINDINGS" and text:
                    findings = text
                elif label == "IMPRESSION" and text:
                    impression = text
            if findings and impression and len(findings) > 15:
                samples.append(build_training_prompt(
                    "X-ray", "Chest", "Adult", "Unknown",
                    "Chest imaging for clinical evaluation",
                    "Routine chest radiograph",
                    findings, impression))
        except Exception:
            continue
    logger.info(f"OpenI XML: {len(samples)} samples")
    return samples


# ============================================================
# 2. CT-RATE — Best FREE CT dataset (HuggingFace, no signup)
# ============================================================

def download_ctrate() -> List[Dict]:
    """CT-RATE: 25,692 chest CT reports. HuggingFace, no signup."""
    try:
        from datasets import load_dataset
        logger.info("Loading CT-RATE from HuggingFace...")
        ds = load_dataset("ibrahimhamamci/CT-RATE", split="train", trust_remote_code=True)
        samples = []
        for item in ds:
            f = str(item.get("findings", "") or "").strip()
            i = str(item.get("impression", "") or item.get("diagnosis", "") or "").strip()
            if f and len(f) > 20:
                if not i:
                    i = "CT findings as described. Clinical correlation recommended."
                samples.append(build_training_prompt(
                    "CT", "Chest",
                    str(item.get("age", "Adult")),
                    str(item.get("gender", "Unknown")),
                    "Chest CT for clinical evaluation",
                    str(item.get("history", "Clinical evaluation")),
                    f, i))
        logger.info(f"CT-RATE: {len(samples)} samples")
        return samples
    except Exception as e:
        logger.warning(f"CT-RATE failed: {e}")
        return []


# ============================================================
# 3. ROCO — Multi-modal radiology dataset (HuggingFace)
#    81,000 mixed radiology images + captions
# ============================================================

def download_roco() -> List[Dict]:
    """
    ROCO: Radiology Objects in COntext.
    81,000 radiology image-caption pairs covering ALL modalities.
    HuggingFace, no signup.
    """
    try:
        from datasets import load_dataset
        logger.info("Loading ROCO from HuggingFace (mixed modalities)...")
        ds = load_dataset("eltorio/ROCO-radiology", split="train[:5000]",
                          trust_remote_code=True)
        samples = []
        for item in ds:
            caption = str(item.get("caption", "") or "").strip()
            if len(caption) < 30:
                continue

            # Infer modality and region from caption keywords
            cap_lower = caption.lower()
            modality = _infer_modality(cap_lower)
            region = _infer_region(cap_lower)

            # Use caption as findings, generate impression
            findings = caption
            impression = _generate_impression_from_caption(caption)

            samples.append(build_training_prompt(
                modality, region, "Adult", "Unknown",
                f"{modality} imaging", "Clinical evaluation",
                findings, impression))

        logger.info(f"ROCO: {len(samples)} samples")
        return samples
    except Exception as e:
        logger.warning(f"ROCO failed: {e}")
        return []


def _infer_modality(text: str) -> str:
    if any(w in text for w in ["mri", "magnetic resonance", "t1", "t2", "flair", "dwi"]):
        return "MRI"
    if any(w in text for w in ["ct ", "computed tomography", "axial", "coronal"]):
        return "CT"
    if any(w in text for w in ["ultrasound", "sonograph", "echograph"]):
        return "Ultrasound"
    if any(w in text for w in ["pet ", "positron"]):
        return "PET"
    if any(w in text for w in ["mammograph", "breast imaging"]):
        return "Mammography"
    if any(w in text for w in ["angiograph", "angiogram"]):
        return "Angiography"
    if any(w in text for w in ["nuclear", "scintigraph", "isotope"]):
        return "Nuclear Medicine"
    return "X-ray"


def _infer_region(text: str) -> str:
    regions = {
        "chest": ["chest", "lung", "pulmonary", "thorax", "pleural", "cardiac", "mediastin"],
        "brain": ["brain", "cerebr", "intracranial", "skull", "head"],
        "abdomen": ["abdomen", "liver", "spleen", "kidney", "pancreas", "bowel", "colon"],
        "pelvis": ["pelvis", "hip", "femur", "acetabul", "iliac"],
        "spine": ["spine", "vertebr", "lumbar", "cervical", "thoracic", "disc"],
        "knee": ["knee", "meniscus", "patella", "tibial", "femoral condyle"],
        "shoulder": ["shoulder", "rotator cuff", "glenohum", "humerus"],
        "breast": ["breast", "mammary"],
        "neck": ["neck", "thyroid", "cervical soft tissue"],
    }
    for region, keywords in regions.items():
        if any(kw in text for kw in keywords):
            return region.title()
    return "Chest"


def _generate_impression_from_caption(caption: str) -> str:
    cap = caption.lower()
    if any(w in cap for w in ["normal", "unremarkable", "no evidence", "no acute"]):
        return "No significant abnormality identified. Clinical correlation recommended."
    if any(w in cap for w in ["fracture", "break", "displaced"]):
        return "Fracture identified as described. Orthopaedic review recommended."
    if any(w in cap for w in ["mass", "tumour", "tumor", "lesion", "nodule"]):
        return "Findings as described above. Further characterisation recommended."
    if any(w in cap for w in ["pneumonia", "consolidat", "infiltrat"]):
        return "Findings consistent with pneumonia. Clinical correlation recommended."
    return "Findings as described. Clinical correlation is recommended."


# ============================================================
# 4. Comprehensive Synthetic Dataset — ALL modalities
#    High-quality expert-written templates
# ============================================================

def generate_synthetic() -> List[Dict]:
    """
    High-quality synthetic reports covering ALL 9 modalities.
    Based on real radiology report patterns.
    """
    logger.info("Generating comprehensive synthetic dataset (all modalities)...")

    templates = [

        # ── X-RAY ─────────────────────────────────────────────────────
        dict(mod="X-ray", reg="Chest", age="45", gen="Male",
             sym="Pre-operative chest assessment", hist="No cardiac history",
             find="lung fields are clear bilaterally. No focal consolidation, pleural effusion, or pneumothorax. Cardiac silhouette is within normal limits. Mediastinum is not widened. Bony thorax is intact.",
             imp="No acute cardiopulmonary abnormality.",
             rec="No further imaging required. Suitable for surgery."),

        dict(mod="X-ray", reg="Chest", age="63", gen="Female",
             sym="Productive cough, fever 38.9C, shortness of breath", hist="Type 2 diabetes",
             find="right lower lobe airspace opacity consistent with consolidation. Air bronchograms present. No pleural effusion. Left lung clear. Cardiac silhouette normal.",
             imp="Findings consistent with right lower lobe pneumonia.",
             rec="Antibiotic therapy as per clinical guidelines. Repeat chest X-ray in 6 weeks to confirm resolution."),

        dict(mod="X-ray", reg="Chest", age="71", gen="Male",
             sym="Increasing dyspnoea, orthopnoea, bilateral leg swelling", hist="Ischaemic heart disease, hypertension",
             find="bilateral pleural effusions, right greater than left. Cardiomegaly with cardiothoracic ratio of 0.62. Upper lobe venous diversion. No focal consolidation.",
             imp="Findings consistent with congestive cardiac failure with bilateral pleural effusions.",
             rec="Cardiology review recommended. Echocardiogram if not recently performed. Diuretic therapy optimisation."),

        dict(mod="X-ray", reg="Pelvis", age="68", gen="Female",
             sym="Hip pain, reduced mobility following fall", hist="Bilateral hip arthroplasty, osteoporosis",
             find="bilateral total hip arthroplasty hardware in satisfactory alignment. No periprosthetic fracture. Acetabular and femoral components well-seated. Diffuse osteopenia. No acute osseous abnormality.",
             imp="Stable bilateral hip arthroplasty. Background osteopenia.",
             rec="Orthopaedic follow-up. DEXA scan for bone density assessment. Calcium and vitamin D supplementation review."),

        dict(mod="X-ray", reg="Chest", age="52", gen="Male",
             sym="Haemoptysis, weight loss, night sweats", hist="Smoker 30 pack years",
             find="irregular spiculated mass in the right upper lobe measuring 3.2cm. No satellite nodules. No mediastinal widening. No pleural effusion.",
             imp="Spiculated right upper lobe mass highly suspicious for primary bronchogenic carcinoma.",
             rec="Urgent CT chest with contrast. PET-CT for staging. Respiratory oncology referral."),

        dict(mod="X-ray", reg="Spine", age="55", gen="Female",
             sym="Lower back pain radiating to left leg", hist="Degenerative disc disease",
             find="multilevel degenerative changes with disc space narrowing at L3/4, L4/5 and L5/S1. Osteophyte formation at multiple levels. No acute fracture. Vertebral body heights maintained. Sacroiliac joints appear unremarkable.",
             imp="Multilevel lumbar spondylosis. Clinical correlation with neurological examination recommended.",
             rec="MRI lumbar spine for disc and neural foraminal assessment. Physiotherapy and analgesia."),

        dict(mod="X-ray", reg="Knee", age="62", gen="Male",
             sym="Knee pain, swelling, difficulty walking", hist="Obesity, previous knee injury",
             find="moderate joint space narrowing in the medial compartment. Osteophyte formation at the medial and lateral femoral condyles and tibial plateau. Subchondral sclerosis medially. No fracture. Soft tissue swelling noted.",
             imp="Moderate medial compartment osteoarthritis.",
             rec="Orthopaedic review for surgical management options. Weight management. Physiotherapy."),

        # ── CT ─────────────────────────────────────────────────────────
        dict(mod="CT", reg="Abdomen", age="34", gen="Female",
             sym="Severe right iliac fossa pain, fever, nausea", hist="No prior surgery",
             find="appendix measures 12mm in diameter with periappendiceal fat stranding and small volume free fluid in the right iliac fossa. Appendicolith at the base. No free intraperitoneal air. Remaining bowel loops unremarkable.",
             imp="Findings consistent with acute appendicitis without perforation.",
             rec="Urgent surgical consultation. Nil by mouth. IV antibiotics."),

        dict(mod="CT", reg="Brain", age="77", gen="Male",
             sym="Sudden onset severe headache, worst of life", hist="Hypertension",
             find="hyperdense material in the subarachnoid space overlying both cerebral hemispheres and within the basal cisterns consistent with subarachnoid haemorrhage. No intraparenchymal haemorrhage. No midline shift. Ventricles not dilated.",
             imp="Subarachnoid haemorrhage. Aneurysmal source to be excluded.",
             rec="Urgent neurosurgical referral. CT angiography of the circle of Willis. ICU admission."),

        dict(mod="CT", reg="Chest", age="66", gen="Female",
             sym="Sudden onset pleuritic chest pain, dyspnoea", hist="Recent long haul flight",
             find="bilateral pulmonary emboli involving the right main pulmonary artery and left upper and lower lobe branches. No right heart strain. No pulmonary infarction. Pleural effusions absent.",
             imp="Bilateral pulmonary emboli.",
             rec="Immediate anticoagulation. Haematology review. CTPA follow-up in 3 months."),

        dict(mod="CT", reg="Abdomen", age="58", gen="Male",
             sym="Jaundice, weight loss, epigastric pain", hist="Alcohol excess",
             find="hypodense mass in the head of the pancreas measuring 3.8 x 3.1cm with upstream pancreatic duct dilatation to 7mm and common bile duct dilatation to 12mm. No hepatic metastases. No ascites. Coeliac axis uninvolved.",
             imp="Pancreatic head mass with biliary and pancreatic duct obstruction. Pancreatic adenocarcinoma must be excluded.",
             rec="Endoscopic ultrasound and biopsy. CA 19-9. Hepatobiliary multidisciplinary team review."),

        dict(mod="CT", reg="Spine", age="48", gen="Male",
             sym="Severe back pain, bilateral leg weakness, urinary retention", hist="No prior back surgery",
             find="large central disc herniation at L4/5 compressing the thecal sac and bilateral nerve roots. Severe spinal canal stenosis at this level. Facet joint arthropathy at L3/4 and L4/5. No fracture.",
             imp="Large L4/5 central disc herniation with cauda equina compression.",
             rec="Urgent neurosurgical referral for emergency decompression. MRI spine for detailed assessment."),

        # ── MRI ────────────────────────────────────────────────────────
        dict(mod="MRI", reg="Brain", age="38", gen="Female",
             sym="New onset seizures, headache", hist="No prior neurological history",
             find="T2/FLAIR hyperintense lesion in the right temporal lobe measuring 2.1cm with mild surrounding oedema. No haemorrhage on susceptibility weighted imaging. Mild enhancement on contrast sequences. No midline shift. Ventricles normal.",
             imp="Right temporal lobe enhancing lesion. High grade glioma or metastasis to be excluded.",
             rec="MR spectroscopy and perfusion imaging. Neurosurgery referral. Systemic staging CT if metastasis suspected."),

        dict(mod="MRI", reg="Knee", age="28", gen="Male",
             sym="Knee pain, swelling, locking after sports injury", hist="Football injury 2 weeks ago",
             find="complete tear of the anterior cruciate ligament with bone bruising of the lateral femoral condyle and posterior lateral tibial plateau. Medial meniscus shows a posterior horn tear. Joint effusion present. Collateral ligaments intact.",
             imp="ACL tear with lateral bone contusion and medial meniscal tear.",
             rec="Orthopaedic surgical review for ACL reconstruction. Physiotherapy. Weight bearing as tolerated."),

        dict(mod="MRI", reg="Spine", age="45", gen="Male",
             sym="Neck pain, right arm paraesthesia, weakness", hist="Office worker, poor posture",
             find="C5/6 posterior disc protrusion with right-sided foraminal stenosis causing compression of the right C6 nerve root. Moderate cervical spondylosis at multiple levels. Cord signal normal. No cord compression.",
             imp="C5/6 disc protrusion with right C6 radiculopathy.",
             rec="Neurosurgery or spine surgery review. Physiotherapy. Nerve root injection if conservative management fails."),

        dict(mod="MRI", reg="Brain", age="72", gen="Male",
             sym="Progressive memory loss, word finding difficulty", hist="Hypertension, hypercholesterolaemia",
             find="generalised cerebral atrophy in excess of that expected for age. Periventricular and subcortical white matter T2 hyperintensities consistent with moderate small vessel disease. Hippocampal atrophy bilaterally. No acute infarct.",
             imp="Findings consistent with moderate Alzheimer's disease with concomitant small vessel disease.",
             rec="Neurology review. Cognitive assessment. Vascular risk factor optimisation."),

        # ── ULTRASOUND ─────────────────────────────────────────────────
        dict(mod="Ultrasound", reg="Abdomen", age="42", gen="Female",
             sym="Right upper quadrant pain, positive Murphy's sign", hist="No abdominal surgery",
             find="gallbladder is distended and contains multiple echogenic foci with posterior acoustic shadowing consistent with cholelithiasis. Gallbladder wall measures 5mm with pericholecystic fluid. Common bile duct 4mm. Liver echotexture normal.",
             imp="Acute cholecystitis with cholelithiasis.",
             rec="Surgical consultation. Nil by mouth. IV antibiotics. Laparoscopic cholecystectomy."),

        dict(mod="Ultrasound", reg="Abdomen", age="55", gen="Male",
             sym="Incidental finding on routine examination", hist="Hypertension",
             find="right kidney measures 10.8cm with a 3.2cm well-defined anechoic cyst in the upper pole with posterior acoustic enhancement. No internal echoes or septations. Left kidney normal. No hydronephrosis. Liver and spleen unremarkable.",
             imp="Simple renal cyst right upper pole — Bosniak category I. No malignant features.",
             rec="No further action required. Routine surveillance ultrasound in 12 months."),

        dict(mod="Ultrasound", reg="Thyroid", age="35", gen="Female",
             sym="Palpable neck lump, asymptomatic", hist="Family history of thyroid disease",
             find="right thyroid lobe contains a 1.8cm hypoechoic nodule with irregular margins and microcalcifications. Increased internal vascularity on Doppler imaging. Left lobe and isthmus normal. No cervical lymphadenopathy.",
             imp="Right thyroid nodule with suspicious sonographic features — TIRADS 5.",
             rec="Fine needle aspiration cytology. Endocrinology referral. TFTs."),

        dict(mod="Ultrasound", reg="Obstetric", age="28", gen="Female",
             sym="Routine 20-week anomaly scan", hist="Primigravida, no complications",
             find="single live intrauterine fetus in cephalic presentation. Fetal biometry consistent with 20+2 weeks gestation. Fetal anatomy survey normal. Placenta posterior, grade 0. Amniotic fluid index 14cm. Cervical length 38mm. No fetal anomaly identified.",
             imp="Normal 20-week anomaly scan. No structural abnormality identified.",
             rec="Routine antenatal care. Repeat growth scan at 28-32 weeks."),

        # ── PET ────────────────────────────────────────────────────────
        dict(mod="PET", reg="Chest", age="61", gen="Male",
             sym="Known right upper lobe lung mass, staging", hist="NSCLC diagnosed on bronchoscopy",
             find="hypermetabolic right upper lobe mass with SUV max 12.4. Hypermetabolic right paratracheal and subcarinal lymph nodes. No contralateral pulmonary lesions. No distant metastases. No osseous involvement.",
             imp="FDG-avid right upper lobe NSCLC with N2 nodal disease (stage IIIA).",
             rec="Multidisciplinary oncology review. Consider concurrent chemoradiotherapy vs surgical resection with neoadjuvant therapy."),

        dict(mod="PET", reg="Brain", age="55", gen="Female",
             sym="Memory loss, personality change", hist="Previous brain tumour resection 2 years ago",
             find="small focus of increased FDG uptake in the right frontal lobe at the site of previous resection measuring 1.2cm with SUV max 4.8. No other areas of hypermetabolism. Background cortical FDG uptake normal.",
             imp="FDG-avid focus at resection site suspicious for local tumour recurrence.",
             rec="Neurosurgery review. MRI brain with contrast for anatomical correlation. Biopsy if clinically indicated."),

        # ── MAMMOGRAPHY ────────────────────────────────────────────────
        dict(mod="Mammography", reg="Breast", age="52", gen="Female",
             sym="Routine screening mammogram", hist="Family history of breast cancer",
             find="bilateral mammograms performed in CC and MLO projections. Breast parenchyma is heterogeneously dense (ACR category C). No suspicious mass, architectural distortion, or microcalcification cluster identified. No nipple discharge or skin changes.",
             imp="No mammographic evidence of malignancy. Routine screening result — BI-RADS 1.",
             rec="Routine annual screening mammogram. Continued breast self-examination."),

        dict(mod="Mammography", reg="Breast", age="48", gen="Female",
             sym="Palpable lump right breast, no skin changes", hist="No prior breast history",
             find="right breast contains a 2.3cm irregular spiculated mass in the upper outer quadrant with associated pleomorphic microcalcifications. No axillary lymphadenopathy on imaging. Left breast unremarkable.",
             imp="Right breast suspicious mass with microcalcifications — BI-RADS 5. Highly suspicious for malignancy.",
             rec="Core needle biopsy under ultrasound guidance. Breast surgery referral. MRI breast for extent of disease."),

        # ── FLUOROSCOPY ────────────────────────────────────────────────
        dict(mod="Fluoroscopy", reg="Abdomen", age="65", gen="Male",
             sym="Dysphagia, weight loss", hist="GORD, Barrett's oesophagus",
             find="barium swallow examination performed. Irregular mucosal narrowing in the mid oesophagus measuring approximately 4cm in length with shouldering at the margins. No hiatus hernia. Gastric mucosa appears normal.",
             imp="Irregular oesophageal stricture suspicious for oesophageal carcinoma.",
             rec="Urgent upper GI endoscopy with biopsy. CT chest abdomen pelvis for staging. Upper GI multidisciplinary team referral."),

        # ── ANGIOGRAPHY ────────────────────────────────────────────────
        dict(mod="Angiography", reg="Cardiac", age="58", gen="Male",
             sym="Chest pain on exertion, positive stress test", hist="Hypertension, hypercholesterolaemia",
             find="coronary angiography demonstrates 90% stenosis of the proximal left anterior descending artery. 70% stenosis of the right coronary artery mid segment. Left circumflex and obtuse marginal arteries are patent. Left ventricular function preserved.",
             imp="Significant two-vessel coronary artery disease with critical LAD stenosis.",
             rec="Cardiothoracic surgery review for coronary artery bypass graft. Optimise medical therapy."),

        # ── NUCLEAR MEDICINE ───────────────────────────────────────────
        dict(mod="Nuclear Medicine", reg="Chest", age="45", gen="Female",
             sym="Dyspnoea, pleuritic chest pain, D-dimer elevated", hist="Recent pelvic surgery",
             find="ventilation-perfusion scintigraphy performed. Normal ventilation. Multiple segmental and subsegmental perfusion defects in the right lower lobe and left upper lobe with normal ventilation — V/Q mismatch. High probability pattern for pulmonary embolism.",
             imp="High probability V/Q scan for pulmonary embolism.",
             rec="Immediate anticoagulation. Haematology and respiratory review. Repeat imaging at 3 months."),
    ]

    samples = []
    for t in templates:
        samples.append(build_training_prompt(
            t["mod"], t["reg"], t["age"], t["gen"],
            t["sym"], t["hist"], t["find"], t["imp"], t["rec"]
        ))

    # Augment to 1000 samples
    augmented = samples.copy()
    while len(augmented) < 1000:
        augmented.append(random.choice(samples).copy())

    logger.info(f"Synthetic: {len(augmented)} samples across all modalities")
    return augmented


# ============================================================
# 5. Custom CSV
# ============================================================

def load_custom_csv(filepath: str) -> List[Dict]:
    import pandas as pd
    df = pd.read_csv(filepath)
    logger.info(f"Loaded CSV: {len(df)} rows, columns: {list(df.columns)}")
    for col in ["findings", "impression"]:
        if col not in df.columns:
            raise ValueError(f"CSV must have column: '{col}'")
    samples = []
    for _, row in df.iterrows():
        f = str(row.get("findings", "")).strip()
        i = str(row.get("impression", "")).strip()
        if f and i and len(f) > 10:
            samples.append(build_training_prompt(
                str(row.get("modality", "X-ray")),
                str(row.get("body_region", "Chest")),
                str(row.get("age", "Adult")),
                str(row.get("gender", "Unknown")),
                str(row.get("symptoms", "Imaging requested")),
                str(row.get("history", "Clinical evaluation")),
                f, i, str(row.get("recommendations", "")),
            ))
    logger.info(f"Custom CSV: {len(samples)} samples")
    return samples


# ============================================================
# Save
# ============================================================

def save_dataset(samples: List[Dict], name: str) -> Path:
    out = DATA_DIR / f"{name}_dataset.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(samples)} samples → {out}")

    # Distribution by modality
    from collections import Counter
    dist = Counter(s.get("modality", "Unknown") for s in samples)
    print("\n📊 Dataset distribution by modality:")
    for mod, count in sorted(dist.items(), key=lambda x: -x[1]):
        bar = "█" * min(count // 50, 40)
        print(f"  {mod:<20} {count:>5}  {bar}")

    preview = DATA_DIR / f"{name}_preview.txt"
    with open(preview, "w", encoding="utf-8") as f:
        for i, s in enumerate(samples[:3]):
            f.write(f"{'='*60}\nSAMPLE {i+1} — {s.get('modality','')} {s.get('body_region','')}\n{'='*60}\n")
            f.write(f"INPUT:\n{s['instruction']}\n\nOUTPUT:\n{s['response']}\n\n")
    return out


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",
                        choices=["openi", "ctrate", "roco", "synthetic", "all", "custom"],
                        default="all")
    parser.add_argument("--file", type=str)
    parser.add_argument("--max_samples", type=int, default=8000)
    args = parser.parse_args()

    all_samples = []

    if args.dataset == "openi":
        all_samples = download_openi()
    elif args.dataset == "ctrate":
        all_samples = download_ctrate()
    elif args.dataset == "roco":
        all_samples = download_roco()
    elif args.dataset == "synthetic":
        all_samples = generate_synthetic()
    elif args.dataset == "custom":
        if not args.file:
            raise ValueError("--file required for custom dataset")
        all_samples = load_custom_csv(args.file)
    elif args.dataset == "all":
        # Combine all available sources
        logger.info("Downloading ALL datasets...")
        all_samples += generate_synthetic()       # always works, 1000 samples
        all_samples += download_openi()           # 7,470 chest X-ray
        all_samples += download_ctrate()          # 25,692 chest CT
        all_samples += download_roco()            # 5,000 mixed modalities
        logger.info(f"Combined total: {len(all_samples)} samples")

    # Shuffle and limit
    random.shuffle(all_samples)
    if len(all_samples) > args.max_samples:
        all_samples = all_samples[:args.max_samples]

    out_path = save_dataset(all_samples, args.dataset)

    print(f"\n✅ Dataset ready: {out_path}")
    print(f"   Total samples: {len(all_samples)}")
    print(f"\nNext: python training/train_unsloth.py --dataset {out_path}")
