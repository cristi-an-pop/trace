import json
import random
from pathlib import Path

from data_eda.normalize import SUPPORTED_V2
from data_eda.splits import assert_dev_only, get_split_patients


QUERY_FAMILIES = (
    "temporal_lab_trend",
    "medication_allergy_check",
    "condition_episode_join",
    "open_clinical_summary",
    "unindexed_option_a",
)
RESOURCE_TYPES = tuple(sorted(SUPPORTED_V2))

_REVIEWED_FAMILY_MAP = {
    "laboratory_endpoints": "temporal_lab_trend",
    "measurement_endpoints": "temporal_lab_trend",
    "snapshot_medication_orders": "medication_allergy_check",
    "out_of_recipe_order_fields": "medication_allergy_check",
    "typed_reference": "condition_episode_join",
    "condition_relationships": "condition_episode_join",
    "multi_encounter_respiratory": "condition_episode_join",
    "longitudinal_social_history": "open_clinical_summary",
}

_NEGATIVE_ALLERGENS = [
    "penicillin",
    "sulfonamides",
    "aspirin or NSAIDs",
    "peanuts",
    "latex",
    "cephalosporins",
]


def _extract_patient_catalog(bundle):
    entries = bundle.get("entry", [])
    obs_counts = {}
    obs_names = {}
    diag_reports = []
    med_names = []
    has_med_ref = False
    med_admin_names = []
    allergies = []
    immunizations = []
    conditions = []
    procedures = []
    imaging = []
    devices = []
    supplies = []
    careplans = []
    careteams = 0
    docrefs = 0

    for entry in entries:
        r = entry.get("resource", {})
        rt = r.get("resourceType")
        if rt == "Observation" and "valueQuantity" in r:
            for c in r.get("code", {}).get("coding", []):
                code = c.get("code")
                disp = c.get("display")
                if code and disp:
                    obs_counts[code] = obs_counts.get(code, 0) + 1
                    obs_names[code] = disp
        elif rt == "DiagnosticReport":
            txt = r.get("code", {}).get("text") or (r.get("code", {}).get("coding") or [{}])[0].get("display")
            if txt:
                diag_reports.append(txt)
        elif rt == "MedicationRequest":
            txt = r.get("medicationCodeableConcept", {}).get("text") or (
                (r.get("medicationCodeableConcept", {}).get("coding") or [{}])[0].get("display")
            )
            if txt:
                med_names.append(txt)
            if "medicationReference" in r:
                has_med_ref = True
        elif rt == "MedicationAdministration":
            txt = r.get("medicationCodeableConcept", {}).get("text") or (
                (r.get("medicationCodeableConcept", {}).get("coding") or [{}])[0].get("display")
            )
            if txt:
                med_admin_names.append(txt)
        elif rt == "AllergyIntolerance":
            txt = r.get("code", {}).get("text") or (r.get("code", {}).get("coding") or [{}])[0].get("display")
            if txt:
                allergies.append(txt)
        elif rt == "Immunization":
            txt = r.get("vaccineCode", {}).get("text") or (r.get("vaccineCode", {}).get("coding") or [{}])[0].get("display")
            if txt:
                immunizations.append(txt)
        elif rt == "Condition":
            txt = r.get("code", {}).get("text") or (r.get("code", {}).get("coding") or [{}])[0].get("display")
            if txt:
                conditions.append(txt)
        elif rt == "Procedure":
            txt = r.get("code", {}).get("text") or (r.get("code", {}).get("coding") or [{}])[0].get("display")
            if txt:
                procedures.append(txt)
        elif rt == "ImagingStudy":
            pc = r.get("procedureCode") or []
            txt = None
            if pc:
                txt = pc[0].get("text") or (pc[0].get("coding") or [{}])[0].get("display")
            if not txt and r.get("series"):
                txt = r["series"][0].get("modality", {}).get("display")
            imaging.append(txt or "diagnostic imaging study")
        elif rt == "Device":
            txt = r.get("type", {}).get("text") or (r.get("deviceName") or [{}])[0].get("name")
            if txt:
                devices.append(txt)
        elif rt == "SupplyDelivery":
            txt = r.get("suppliedItem", {}).get("itemCodeableConcept", {}).get("text")
            if txt:
                supplies.append(txt)
        elif rt == "CarePlan":
            cats = r.get("category") or []
            txt = cats[0].get("text") if cats else None
            if not txt and cats:
                txt = (cats[0].get("coding") or [{}])[0].get("display")
            careplans.append(txt or "care plan")
        elif rt == "CareTeam":
            careteams += 1
        elif rt == "DocumentReference":
            docrefs += 1

    obs_multi = [(code, obs_names[code]) for code, cnt in sorted(obs_counts.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= 2]
    obs_any = [(code, obs_names[code]) for code in sorted(obs_names)]
    disorders = [c for c in conditions if "(disorder)" in c.lower()]
    return {
        "obs_items": obs_multi or obs_any,
        "diag_reports": list(dict.fromkeys(diag_reports)),
        "med_names": list(dict.fromkeys(med_names)),
        "has_med_ref": has_med_ref,
        "med_admin_names": list(dict.fromkeys(med_admin_names)),
        "allergies": list(dict.fromkeys(allergies)),
        "immunizations": list(dict.fromkeys(immunizations)),
        "conditions": list(dict.fromkeys(disorders or conditions)),
        "procedures": list(dict.fromkeys(procedures)),
        "imaging": list(dict.fromkeys(imaging)),
        "devices": list(dict.fromkeys(devices)),
        "supplies": list(dict.fromkeys(supplies)),
        "careplans": list(dict.fromkeys(careplans)),
        "has_careteam": careteams > 0,
        "has_docref": docrefs > 0,
    }


def _short_name(text):
    return text.split(" (")[0].strip()


def load_reviewed_dev_questions(reviews_dir=Path("evidence/reviews/questions")):
    """Load deduplicated Seminar 4 dev-only human-reviewed cards without candidate answers."""
    path_to_pid = {p["path"]: p["patient_id"] for p in get_split_patients("development")}
    latest = {}
    for file_path in sorted(Path(reviews_dir).glob("*.json")):
        rec = json.loads(file_path.read_text())
        if rec.get("split") != "development_only":
            raise ValueError(f"Non-development review record found: {file_path}")
        rc = rec.get("reviewed_card")
        if not rc:
            continue
        cid = rc["id"]
        if cid not in latest or rec["saved_at"] > latest[cid]["saved_at"]:
            latest[cid] = rec

    bundles = {}
    items = []
    for cid, rec in sorted(latest.items()):
        src = rec["source_path"]
        pid = path_to_pid.get(src)
        if pid is None:
            raise ValueError(f"Reviewed card {cid} source {src} is outside development split")
        assert_dev_only([pid])
        rc = rec["reviewed_card"]
        if src not in bundles:
            bundles[src] = json.loads(Path(src).read_text())
        entries = bundles[src]["entry"]
        scope_indices = rec.get("selection_scope_entries") or rc.get("selection_scope_entries") or []
        target_types = sorted({
            entries[idx]["resource"]["resourceType"]
            for idx in scope_indices
            if 0 <= idx < len(entries) and entries[idx]["resource"]["resourceType"] in SUPPORTED_V2
        })
        raw_fam = rc.get("family")
        if raw_fam in _REVIEWED_FAMILY_MAP:
            family = _REVIEWED_FAMILY_MAP[raw_fam]
        elif "active-orders" in cid:
            family = "medication_allergy_check"
        elif "encounter-scope" in cid:
            family = "condition_episode_join"
        else:
            family = "temporal_lab_trend"
        items.append({
            "id": f"reviewed:{cid}",
            "patient_id": pid,
            "question": rc["question"],
            "query_family": family,
            "query_families": [family],
            "is_multi_intent": False,
            "target_resource_types": target_types,
            "template_group_id": f"rev:{raw_fam or family}",
            "source": "dev_reviewed",
        })
    return items


def _pick_slot(rng, options):
    idx = rng.randrange(len(options))
    return idx, options[idx]


def _temporal_examples(pid, cat, rng, idx_offset):
    obs_code, obs_disp = rng.choice(cat["obs_items"])
    obs_short = _short_name(obs_disp)
    report = rng.choice(cat["diag_reports"]) if cat["diag_reports"] else "diagnostic lab panel"
    med = _short_name(rng.choice(cat["med_names"])) if cat["med_names"] else None

    s1, t1 = _pick_slot(rng, [
        (f"Among final observations for {obs_short} (LOINC {obs_code}), what are the earliest and latest recorded values and their difference?", ["Observation"]),
        (f"How did this patient's {obs_short} change between the first measurement and most recent result?", ["Observation"]),
        (f"Give the longitudinal trajectory and min/max endpoints for {obs_disp}.", ["Observation"]),
        (f"What is the net delta from baseline to latest recorded {obs_short}?", ["Observation"]),
    ])
    s2, t2 = _pick_slot(rng, [
        (f"Check all {obs_short} measurements across visits and flag any same-timestamp discrepancies.", ["Observation", "Encounter"]),
        (f"Compare {obs_short} readings across DiagnosticReport panels ({report}) and individual observations.", ["Observation", "DiagnosticReport"]),
        (f"Trace {obs_short} values over time along with the encounter dates when each lab was drawn.", ["Observation", "Encounter"]),
        (f"Are there conflicting or duplicate {obs_short} lab results recorded on the same day or panel?", ["Observation", "DiagnosticReport"]),
    ])
    if med:
        s3, t3 = _pick_slot(rng, [
            (f"Did {obs_short} improve or worsen after {med} was prescribed?", ["Observation", "MedicationRequest"]),
            (f"Review the trend in {obs_short} relative to {med} orders and diagnostic reports.", ["Observation", "DiagnosticReport", "MedicationRequest"]),
            (f"Track {obs_short} before and following {med} initiation across available lab dates.", ["Observation", "MedicationRequest"]),
        ])
        s3_tag = f"med:{s3}"
    else:
        s3, t3 = _pick_slot(rng, [
            (f"Summarize serial {obs_short} results and associated {report} reports chronologically.", ["Observation", "DiagnosticReport"]),
            (f"List all {obs_short} timestamps and encounter classes in chronological order.", ["Observation", "Encounter"]),
        ])
        s3_tag = f"nomed:{s3}"
    chosen = [(f"temp:t1:{s1}", t1), (f"temp:t2:{s2}", t2), (f"temp:t3:{s3_tag}", t3)]
    return [
        {
            "id": f"gen:{pid[:8]}:temp:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": "temporal_lab_trend",
            "query_families": ["temporal_lab_trend"],
            "is_multi_intent": False,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, targets)) in enumerate(chosen)
    ]


def _medication_examples(pid, cat, rng, idx_offset):
    med = _short_name(rng.choice(cat["med_names"])) if cat["med_names"] else "any prescribed medication"
    med_admin = _short_name(rng.choice(cat["med_admin_names"])) if cat["med_admin_names"] else None
    allergy = _short_name(rng.choice(cat["allergies"])) if cat["allergies"] else rng.choice(_NEGATIVE_ALLERGENS)
    imm = _short_name(rng.choice(cat["immunizations"])) if cat["immunizations"] else "influenza vaccine"

    med_targets = ["MedicationRequest"] + (["Medication"] if cat["has_med_ref"] else [])
    s1, t1 = _pick_slot(rng, [
        ("Which medication orders are currently active, what drug is prescribed, and who is the requester?", med_targets),
        (f"List all prescriptions for {med} with status, authored date, and ordering clinician.", med_targets),
        ("Review active versus completed MedicationRequest records and resolved Medication targets.", sorted(set(med_targets + ["Medication"]))),
        ("What drugs has this patient been prescribed and are any prescriptions still active?", med_targets),
    ])
    s2, t2 = _pick_slot(rng, [
        (f"Does this patient have any documented allergy or intolerance to {allergy}, and is it safe to prescribe {med}?", sorted(set(["AllergyIntolerance", "MedicationRequest"]))),
        ("List all recorded AllergyIntolerance entries, clinical status, criticality, and reactions.", ["AllergyIntolerance", "Patient"]),
        (f"Check documented drug or substance allergies including {allergy} before ordering new therapy.", ["AllergyIntolerance", "MedicationRequest"]),
        ("Are any recorded medication orders contraindicated by documented allergies?", ["AllergyIntolerance", "MedicationRequest", "Medication"]),
    ])
    admin_targets = ["MedicationAdministration", "MedicationRequest"] + (["Medication"] if cat["has_med_ref"] or med_admin else [])
    imm_targets = ["Immunization", "AllergyIntolerance"]
    s3, t3 = _pick_slot(rng, [
        (f"Was {med_admin or med} actually administered (MedicationAdministration) rather than only ordered?", sorted(set(admin_targets))),
        (f"Check immunization records for {imm} and note any allergy precautions.", imm_targets),
        ("Summarize vaccination history (Immunization) alongside current medication intolerances.", ["Immunization", "AllergyIntolerance", "Patient"]),
        ("Which medications were administered during care versus ordered as outpatient prescriptions?", sorted(set(["MedicationAdministration", "MedicationRequest", "Medication"]))),
    ])
    chosen = [(f"med:t1:{s1}", t1), (f"med:t2:{s2}", t2), (f"med:t3:{s3}", t3)]
    return [
        {
            "id": f"gen:{pid[:8]}:med:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": "medication_allergy_check",
            "query_families": ["medication_allergy_check"],
            "is_multi_intent": False,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, targets)) in enumerate(chosen)
    ]


def _episode_examples(pid, cat, rng, idx_offset):
    cond = _short_name(rng.choice(cat["conditions"]))
    proc = _short_name(rng.choice(cat["procedures"])) if cat["procedures"] else "clinical procedure"
    img = _short_name(rng.choice(cat["imaging"])) if cat["imaging"] else "diagnostic imaging"
    dev = _short_name(rng.choice(cat["devices"])) if cat["devices"] else "implanted device"
    sup = _short_name(rng.choice(cat["supplies"])) if cat["supplies"] else "medical supply"
    cp = _short_name(rng.choice(cat["careplans"])) if cat["careplans"] else "care plan"

    s1, t1 = _pick_slot(rng, [
        (f"Which encounters, procedures ({proc}), and clinical notes are linked to {cond}?", ["Condition", "Encounter", "Procedure", "DocumentReference"]),
        (f"Build a chronological episode trace for {cond} connecting onset, encounter class, and DocumentReference notes.", ["Condition", "Encounter", "DocumentReference"]),
        (f"What procedures and medications were tied to the encounter where {cond} was diagnosed?", ["Condition", "Encounter", "Procedure", "MedicationRequest"]),
    ])
    s2, t2 = _pick_slot(rng, [
        (f"Which {cp} goals, CareTeam participants, and SupplyDelivery items ({sup}) address {cond}?", ["Condition", "CarePlan", "CareTeam", "SupplyDelivery"]),
        (f"Trace the CarePlan and CareTeam assigned for {cond} along with linked encounters.", ["Condition", "CarePlan", "CareTeam", "Encounter"]),
        (f"What supplies ({sup}) and ongoing care plans were documented for {cond}?", ["Condition", "CarePlan", "SupplyDelivery", "Encounter"]),
    ])
    s3, t3 = _pick_slot(rng, [
        (f"Were any ImagingStudy exams ({img}) or medical Devices ({dev}) documented around {cond} or {proc}?", ["Condition", "Encounter", "ImagingStudy", "Device"]),
        (f"Which encounters include {img} imaging or {dev} device placement and {proc}?", ["Encounter", "ImagingStudy", "Device", "Procedure"]),
        (f"Connect {cond} to any diagnostic imaging ({img}), procedures ({proc}), and clinical notes.", ["Condition", "ImagingStudy", "Procedure", "DocumentReference"]),
    ])
    chosen = [(f"ep:t1:{s1}", t1), (f"ep:t2:{s2}", t2), (f"ep:t3:{s3}", t3)]
    return [
        {
            "id": f"gen:{pid[:8]}:ep:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": "condition_episode_join",
            "query_families": ["condition_episode_join"],
            "is_multi_intent": False,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, targets)) in enumerate(chosen)
    ]


def _summary_examples(pid, cat, rng, idx_offset):
    s1, t1 = _pick_slot(rng, [
        ("Provide a comprehensive pre-visit clinical summary covering demographics, active problems, medications, allergies, and recent labs.", ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Observation", "Encounter"]),
        ("Give an end-to-end clinical handoff brief for this patient's chart.", ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Observation", "Encounter"]),
        ("Summarize the patient's overall health history, chronic diagnoses, and active treatments.", ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Encounter"]),
    ])
    s2, t2 = _pick_slot(rng, [
        ("Synthesize the patient's longitudinal medical record including clinical notes, diagnostic reports, and key vitals.", ["Patient", "Condition", "DocumentReference", "DiagnosticReport", "Observation", "Encounter"]),
        ("Prepare a full chart overview combining narrative DocumentReference notes, diagnoses, and recent procedures.", ["Patient", "Condition", "DocumentReference", "Procedure", "Observation", "Encounter"]),
        ("What are the key clinical problems, diagnostic findings, and clinical note takeaways across this patient's history?", ["Patient", "Condition", "DiagnosticReport", "DocumentReference", "Observation"]),
    ])
    s3, t3 = _pick_slot(rng, [
        ("Summarize preventive care, immunizations, active care plans, allergies, and current medications for this patient.", ["Patient", "Condition", "MedicationRequest", "CarePlan", "Immunization", "AllergyIntolerance"]),
        ("Give a broad patient summary covering care plans, care team involvement, procedures, and active conditions.", ["Patient", "Condition", "CarePlan", "CareTeam", "Procedure", "MedicationRequest"]),
        ("Overview of demographics, major medical episodes, devices or procedures, and active orders.", ["Patient", "Condition", "Procedure", "Device", "MedicationRequest", "Encounter"]),
    ])
    chosen = [(f"sum:t1:{s1}", t1), (f"sum:t2:{s2}", t2), (f"sum:t3:{s3}", t3)]
    return [
        {
            "id": f"gen:{pid[:8]}:sum:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": "open_clinical_summary",
            "query_families": ["open_clinical_summary"],
            "is_multi_intent": False,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, targets)) in enumerate(chosen)
    ]


def _billing_examples(pid, cat, rng, idx_offset):
    s1, t1 = _pick_slot(rng, [
        ("List the most recent healthcare Claim total amounts and billing status from the raw bundle.", ["Patient", "Encounter"]),
        ("How much was billed across insurance Claim records and what are the itemized charges?", ["Patient", "Encounter"]),
        ("Retrieve the newest unindexed Claim entries with billable period and total cost.", ["Patient"]),
        ("Show recent healthcare claims, billing totals, and payer claim status.", ["Patient", "Encounter"]),
    ])
    s2, t2 = _pick_slot(rng, [
        ("Summarize ExplanationOfBenefit (EOB) adjudication totals and insurer payment amounts.", ["Patient", "Encounter"]),
        ("Explain the payer EOB benefit statements, reimbursed amounts, and claim status.", ["Patient"]),
        ("Inspect ExplanationOfBenefit records in the raw bundle for paid vs submitted totals.", ["Patient", "Encounter"]),
        ("List recent EOB claims adjudication outcomes and billing breakdowns.", ["Patient"]),
    ])
    s3, t3 = _pick_slot(rng, [
        ("Check bundle Provenance records, recording timestamps, and unindexed billing entries.", ["Patient"]),
        ("What Provenance metadata and ExplanationOfBenefit or Claim records exist in the unindexed raw bundle?", ["Patient"]),
        ("Show billing, insurance claim, and Provenance audit details outside the clinical index.", ["Patient"]),
        ("Audit unindexed Claim, EOB, and Provenance entries for recent billing activity.", ["Patient", "Encounter"]),
    ])
    chosen = [(f"bill:t1:{s1}", t1), (f"bill:t2:{s2}", t2), (f"bill:t3:{s3}", t3)]
    return [
        {
            "id": f"gen:{pid[:8]}:bill:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": "unindexed_option_a",
            "query_families": ["unindexed_option_a"],
            "is_multi_intent": False,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, targets)) in enumerate(chosen)
    ]


def _multi_intent_examples(pid, cat, rng, idx_offset):
    obs_code, obs_disp = rng.choice(cat["obs_items"])
    obs_short = _short_name(obs_disp)
    med = _short_name(rng.choice(cat["med_names"])) if cat["med_names"] else "metformin"
    allergy = _short_name(rng.choice(cat["allergies"])) if cat["allergies"] else rng.choice(_NEGATIVE_ALLERGENS)
    cond = _short_name(rng.choice(cat["conditions"]))

    c1 = (
        f"Check the earliest and latest {obs_short} (LOINC {obs_code}) trend, verify any allergy to {allergy}, and review active {med} orders.",
        ["temporal_lab_trend", "medication_allergy_check"],
        ["Observation", "MedicationRequest", "AllergyIntolerance"],
    )
    s2, c2 = _pick_slot(rng, [
        (
            f"Show the {obs_short} lab trajectory, screen for {allergy} allergy, and list recent insurance claims and EOB totals.",
            ["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"],
            ["Observation", "AllergyIntolerance", "MedicationRequest", "Patient"],
        ),
        (
            f"Compare baseline vs latest {obs_short} values, check {allergy} allergies, and retrieve recent billing Claim amounts.",
            ["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"],
            ["Observation", "AllergyIntolerance", "Patient", "Encounter"],
        ),
    ])
    s3, c3 = _pick_slot(rng, [
        (
            f"Trace encounters and procedures linked to {cond}, check active {med} prescriptions, and flag any {allergy} allergy.",
            ["condition_episode_join", "medication_allergy_check"],
            ["Condition", "Encounter", "Procedure", "MedicationRequest", "AllergyIntolerance"],
        ),
        (
            f"Review the {obs_short} trend over time and list the most recent healthcare Claim billing totals.",
            ["temporal_lab_trend", "unindexed_option_a"],
            ["Observation", "Patient", "Encounter"],
        ),
        (
            f"Check active {med} and {allergy} allergy safety, plus inspect recent ExplanationOfBenefit and Claim records.",
            ["medication_allergy_check", "unindexed_option_a"],
            ["MedicationRequest", "AllergyIntolerance", "Patient"],
        ),
    ])
    chosen = [("multi:c1", c1), (f"multi:c2:{s2}", c2), (f"multi:c3:{s3}", c3)]
    return [
        {
            "id": f"gen:{pid[:8]}:multi:{idx_offset + k}",
            "patient_id": pid,
            "question": q,
            "query_family": fams[0],
            "query_families": fams,
            "is_multi_intent": True,
            "target_resource_types": sorted(set(targets)),
            "template_group_id": tg,
            "source": "dev_generated",
        }
        for k, (tg, (q, fams, targets)) in enumerate(chosen)
    ]


_AMBIGUOUS_NEGATIVES = [
    "Tell me something interesting",
    "Any updates here?",
    "What is going on overall?",
    "Check last month please",
    "Remind me of the main thing",
    "Hello, can you help me out?",
    "What should I know right now?",
    "How are things looking today?",
    "Pull up the relevant bits",
    "Is that bad or fine?",
    "Can you clarify what happened?",
    "Who handled that earlier?",
    "Wait, check the other item",
    "Any red flags I missed?",
    "Give me a quick answer",
    "Follow up on yesterday's note",
    "What does this mean clinically?",
    "Explain why this might happen",
    "Good morning, thanks for your help",
    "What was my previous question?",
    "Did anything change recently?",
    "Please take another look",
    "Are we missing any context?",
    "Compare with last time",
    "Where did that come from?",
    "Tell me about this topic",
    "Can you double check everything?",
    "Let's look at the numbers",
    "What is the story here?",
    "Quick check on this case",
    "Thanks, goodbye",
    "Who are you and what can you do?",
]


def _ambiguous_negative_examples(dev_patients):
    """Out-of-scope / vague queries labeled empty across all 5 clinical families for Platt calibration."""
    out = []
    for k, q in enumerate(_AMBIGUOUS_NEGATIVES):
        pid = dev_patients[k % len(dev_patients)]["patient_id"]
        out.append({
            "id": f"gen:{pid[:8]}:ambig:{k}",
            "patient_id": pid,
            "question": q,
            "query_family": "__ambiguous__",
            "query_families": [],
            "is_multi_intent": False,
            "is_ambiguous_negative": True,
            "target_resource_types": [],
            "template_group_id": f"ambig:{k % 8}",
            "source": "dev_generated",
        })
    return out


def build_dev_query_dataset(seed=42, include_reviewed=True):
    """Build patient-grounded query dataset strictly from the 80 development patients."""
    dev_patients = get_split_patients("development")
    assert_dev_only([p["patient_id"] for p in dev_patients])
    rng = random.Random(seed)
    examples = []
    for patient in dev_patients:
        pid = patient["patient_id"]
        bundle = json.loads(Path(patient["path"]).read_text())
        cat = _extract_patient_catalog(bundle)
        examples.extend(_temporal_examples(pid, cat, rng, 0))
        examples.extend(_medication_examples(pid, cat, rng, 0))
        examples.extend(_episode_examples(pid, cat, rng, 0))
        examples.extend(_summary_examples(pid, cat, rng, 0))
        examples.extend(_billing_examples(pid, cat, rng, 0))
        examples.extend(_multi_intent_examples(pid, cat, rng, 0))
    examples.extend(_ambiguous_negative_examples(dev_patients))
    if include_reviewed:
        examples.extend(load_reviewed_dev_questions())
    assert_dev_only([ex["patient_id"] for ex in examples])
    return examples


def build_paraphrase_and_ambiguity_probes():
    """Unseen colloquial/shorthand paraphrase probes plus intentionally ambiguous fallback probes."""
    paraphrases = [
        # temporal_lab_trend
        {"question": "Kidney function serum creatinine arc from oldest reading to newest", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation"]},
        {"question": "How much did HbA1c budge between baseline and last follow-up?", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation"]},
        {"question": "Are two lab draws for blood glucose conflicting at the exact same timestamp?", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation", "Encounter"]},
        {"question": "Trend in systolic blood pressure and body weight across outpatient checkups", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation", "Encounter"]},
        {"question": "Did LDL cholesterol drop after starting statin therapy?", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation", "MedicationRequest"]},
        {"question": "Serial lipid panel report progression over the last decade", "query_family": "temporal_lab_trend", "query_families": ["temporal_lab_trend"], "target_resource_types": ["Observation", "DiagnosticReport"]},
        # medication_allergy_check
        {"question": "Any documented sulfa or penicillin hypersensitivity before prescribing?", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["AllergyIntolerance", "MedicationRequest"]},
        {"question": "What active Rx drugs is the patient taking and who signed off on them?", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["MedicationRequest", "Medication"]},
        {"question": "Check flu and tetanus shot immunization status plus food allergies", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["Immunization", "AllergyIntolerance"]},
        {"question": "Were any medications actually infused or given vs merely ordered?", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["MedicationAdministration", "MedicationRequest"]},
        {"question": "Screen the chart for ibuprofen or acetaminophen intolerances", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["AllergyIntolerance", "MedicationRequest"]},
        {"question": "List current antihypertensive prescriptions and resolved Medication targets", "query_family": "medication_allergy_check", "query_families": ["medication_allergy_check"], "target_resource_types": ["MedicationRequest", "Medication"]},
        # condition_episode_join
        {"question": "Which clinic visits and procedures followed the acute bronchitis diagnosis?", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Condition", "Encounter", "Procedure"]},
        {"question": "Show imaging scans and implanted devices linked to that hospitalization", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Encounter", "ImagingStudy", "Device"]},
        {"question": "What care plan, care team, and medical supplies are connected to diabetes?", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Condition", "CarePlan", "CareTeam", "SupplyDelivery"]},
        {"question": "Connect the viral sinusitis diagnosis to encounter notes and prescriptions", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Condition", "Encounter", "DocumentReference", "MedicationRequest"]},
        {"question": "Which surgical procedures and DocumentReference notes belong to the emergency visit?", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Encounter", "Procedure", "DocumentReference"]},
        {"question": "Trace anemia onset date, linked encounter class, and follow-up care plan", "query_family": "condition_episode_join", "query_families": ["condition_episode_join"], "target_resource_types": ["Condition", "Encounter", "CarePlan"]},
        # open_clinical_summary
        {"question": "Give me a quick morning rounds handoff brief for this patient", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Observation", "Encounter"]},
        {"question": "Big-picture clinical overview before today's primary care appointment", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Observation", "Encounter"]},
        {"question": "Summarize the whole medical chart including clinical notes and major problems", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "DocumentReference", "DiagnosticReport", "Observation", "Encounter"]},
        {"question": "Holistic patient snapshot: diagnoses, meds, allergies, vaccines, care plans", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Immunization", "CarePlan"]},
        {"question": "What is this patient's full background and current clinical status?", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "MedicationRequest", "AllergyIntolerance", "Encounter"]},
        {"question": "Pull together demographics, chronic illnesses, labs, and physician notes", "query_family": "open_clinical_summary", "query_families": ["open_clinical_summary"], "target_resource_types": ["Patient", "Condition", "Observation", "DocumentReference", "DiagnosticReport"]},
        # unindexed_option_a
        {"question": "How much was billed on insurance claims?", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient", "Encounter"]},
        {"question": "Explain the provenance and EOB totals", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient"]},
        {"question": "Show itemized hospital charges and payer claim adjudications", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient", "Encounter"]},
        {"question": "Inspect unindexed billing Claims and ExplanationOfBenefit dollar amounts", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient"]},
        {"question": "What insurance coverage claims were submitted in the latest billing period?", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient", "Encounter"]},
        {"question": "Audit bundle Provenance entries and raw billing records", "query_family": "unindexed_option_a", "query_families": ["unindexed_option_a"], "target_resource_types": ["Patient"]},
    ]
    multi_intent = [
        {"question": "Show creatinine trend, check penicillin allergy, and list recent claims", "query_families": ["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"], "target_resource_types": ["Observation", "AllergyIntolerance", "Patient"]},
        {"question": "Compare earliest and latest HbA1c values and check active metformin prescriptions", "query_families": ["temporal_lab_trend", "medication_allergy_check"], "target_resource_types": ["Observation", "MedicationRequest"]},
        {"question": "Check sulfa allergy status and summarize ExplanationOfBenefit billing claims", "query_families": ["medication_allergy_check", "unindexed_option_a"], "target_resource_types": ["AllergyIntolerance", "Patient"]},
        {"question": "Trace diabetes encounters and procedures alongside active medications and allergies", "query_families": ["condition_episode_join", "medication_allergy_check"], "target_resource_types": ["Condition", "Encounter", "Procedure", "MedicationRequest", "AllergyIntolerance"]},
        {"question": "Track LDL cholesterol delta from baseline to latest and inspect recent hospital Claim totals", "query_families": ["temporal_lab_trend", "unindexed_option_a"], "target_resource_types": ["Observation", "Patient", "Encounter"]},
        {"question": "Check baseline vs latest eGFR, screen ibuprofen allergy, and review recent insurance claims", "query_families": ["temporal_lab_trend", "medication_allergy_check", "unindexed_option_a"], "target_resource_types": ["Observation", "AllergyIntolerance", "MedicationRequest", "Patient"]},
    ]
    ambiguous = [
        "Anything I should worry about?",
        "Check the chart",
        "What about last Tuesday?",
        "Show everything",
        "Anything unusual I should notice?",
        "Status update?",
        "Can you check the latest stuff?",
        "Is this normal?",
        "Check entry details",
        "Look closer at that",
    ]
    return {"paraphrases": paraphrases, "multi_intent": multi_intent, "ambiguous": ambiguous}
