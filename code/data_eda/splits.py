import json
from pathlib import Path


SPLITS_PATH = Path("data_eda/config/patient-splits.json")


def load_patient_splits(path=SPLITS_PATH):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != "patient-split-v1":
        raise ValueError("Unexpected patient-splits schema")
    patients = data.get("patients", [])
    dev_ids = {p["patient_id"] for p in patients if p["split"] == "development"}
    eval_ids = {p["patient_id"] for p in patients if p["split"] == "evaluation"}
    if len(dev_ids) != 80 or len(eval_ids) != 32 or (dev_ids & eval_ids):
        raise ValueError("Patient split integrity check failed")
    return data


def get_split_patients(split, path=SPLITS_PATH):
    if split not in {"development", "evaluation"}:
        raise ValueError(f"Unknown patient split: {split}")
    data = load_patient_splits(path)
    return [p for p in data["patients"] if p["split"] == split]


def get_split_ids(split, path=SPLITS_PATH):
    return {p["patient_id"] for p in get_split_patients(split, path=path)}


def assert_dev_only(patient_ids, path=SPLITS_PATH):
    ids = set(patient_ids)
    if not ids:
        raise ValueError("Patient ID set cannot be empty")
    dev_ids = get_split_ids("development", path=path)
    eval_ids = get_split_ids("evaluation", path=path)
    leaked = ids & eval_ids
    if leaked:
        raise ValueError(f"Evaluation split leakage detected for patient IDs: {sorted(leaked)[:5]}")
    unknown = ids - dev_ids
    if unknown:
        raise ValueError(f"Unknown patient IDs outside development split: {sorted(unknown)[:5]}")
