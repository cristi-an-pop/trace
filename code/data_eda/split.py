import hashlib
import json
from pathlib import Path


def assignment(inventory, config, development_id):
    rows = []
    seen = set()
    for patient in inventory:
        if len(patient["patient_ids"]) != 1:
            raise ValueError("Expected one patient ID per published bundle")
        patient_id = patient["patient_ids"][0]
        if patient_id in seen:
            raise ValueError("Duplicate patient ID: group snapshots before splitting")
        seen.add(patient_id)
        rows.append({"patient_id": patient_id, "path": patient["path"], "sha256": patient["sha256"]})
    if development_id not in seen:
        raise ValueError("Inspected development patient missing")
    if len(rows) != config["development_patients"] + config["evaluation_patients"]:
        raise ValueError("Configured split sizes do not match inventory")
    rows.sort(key=lambda row: (row["patient_id"] != development_id,
                              hashlib.sha256((config["split_seed"] + ":" + row["patient_id"]).encode()).hexdigest()))
    for i, row in enumerate(rows):
        row["split"] = "development" if i < config["development_patients"] else "evaluation"
    return {"schema": "patient-split-v1", "seed": config["split_seed"],
            "forced_development": [development_id],
            "disclosure": "Whole-cohort descriptive EDA and inventory inspection preceded this split. Stanley was inspected and labeled before assignment. Evaluation is reserved for future task labels/model comparison, not wholly unseen raw data.",
            "patients": rows}


def main():
    inventory_path = Path(".context/datasets/synthea-sample/patients.json")
    inventory = json.loads(inventory_path.read_text())
    case = json.loads(Path("data_eda/config/cases/stanley.json").read_text())
    patient = next(p for p in inventory if p["sha256"] == case["source_sha256"])
    config = json.loads(Path("data_eda/config/split.json").read_text())
    result = assignment(inventory, config, patient["patient_ids"][0])
    result["inventory_sha256"] = hashlib.sha256(inventory_path.read_bytes()).hexdigest()
    destination = Path("data_eda/config/patient-splits.json")
    if destination.exists() and json.loads(destination.read_text()) != result:
        raise ValueError("Existing split differs; investigate rather than overwrite")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified assignment: {config['development_patients']} development / {config['evaluation_patients']} evaluation; {len(result['patients'])} unique patients")


if __name__ == "__main__":
    main()
