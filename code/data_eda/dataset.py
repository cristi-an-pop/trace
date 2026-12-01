import hashlib
import json
import statistics
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "84f59805d481b9f01f3141ef39e68bdbbeb80132"
REPOSITORY = "synthetichealth/synthea-sample-data"
ARCHIVE_NAME = "synthea_sample_data_fhir_latest.zip"
UPSTREAM_PATH = "downloads/latest/" + ARCHIVE_NAME
URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{UPSTREAM_PATH}"
API_URL = f"https://api.github.com/repos/{REPOSITORY}/contents/{UPSTREAM_PATH}?ref={COMMIT}"
DEST = ROOT / "data" / "synthea-sample"
METADATA = ROOT / ".context" / "datasets" / "synthea-sample"


def get(url):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "ICR-dataset-acquisition"}),
        timeout=120,
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_dates(resource):
    """Clinical date candidates only; no birthdates or meta.lastUpdated."""
    dates = []
    for field in ("effectiveDateTime", "onsetDateTime", "abatementDateTime",
                  "performedDateTime", "authoredOn", "occurrenceDateTime"):
        value = resource.get(field)
        if isinstance(value, str) and len(value) >= 10:
            dates.append(value[:10])
    for field in ("period", "effectivePeriod", "performedPeriod", "onsetPeriod"):
        value = resource.get(field, {})
        if isinstance(value, dict):
            for boundary in ("start", "end"):
                date = value.get(boundary)
                if isinstance(date, str) and len(date) >= 10:
                    dates.append(date[:10])
    return dates


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    with get(API_URL) as response:
        upstream = json.load(response)
    archive = DEST / ARCHIVE_NAME
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        try:
            with get(URL) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            payload = partial.read_bytes()
            blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if len(payload) != upstream["size"] or blob != upstream["sha"]:
                raise ValueError("Downloaded archive does not match pinned GitHub blob")
            partial.rename(archive)
        finally:
            partial.unlink(missing_ok=True)
    payload = archive.read_bytes()
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if len(payload) != upstream["size"] or blob != upstream["sha"]:
        raise ValueError("Existing archive differs from pinned GitHub blob; refusing overwrite")
    del payload

    files = []
    patients = []
    types = Counter()
    bundle_types = Counter()
    profiles = Counter()
    exporter_metadata = []
    extracted_root = DEST / "extracted"
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        expanded_size = sum(member.file_size for member in members)
        if expanded_size > 2 * 1024**3:
            raise ValueError("Archive exceeds the 2 GiB acquisition limit")
        for member in members:
            rel = PurePosixPath(member.filename)
            if rel.is_absolute() or ".." in rel.parts or "\\" in member.filename:
                raise ValueError("Unsafe archive path: " + member.filename)
            if member.is_dir():
                continue
            content = zipped.read(member)  # zipfile also checks the member CRC.
            path = extracted_root.joinpath(*rel.parts)
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"Existing extracted file changed: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(content)
            info = {"path": str(path.relative_to(ROOT)), "archive_member": member.filename,
                    "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            if path.suffix.lower() == ".json":
                document = json.loads(content)
                info["resource_type"] = document.get("resourceType")
                resources = [entry["resource"] for entry in document.get("entry", []) if "resource" in entry]
                if document.get("resourceType") == "Bundle":
                    bundle_types[document.get("type", "unspecified")] += 1
                else:
                    resources = [document]
                counts = Counter(resource.get("resourceType", "unknown") for resource in resources)
                types.update(counts)
                info["resources"] = len(resources)
                for resource in resources:
                    profiles.update(resource.get("meta", {}).get("profile", []))
                    if resource.get("resourceType") == "Parameters":
                        exporter_metadata.append({"path": info["path"], "resource": resource})
                patient_resources = [r for r in resources if r.get("resourceType") == "Patient"]
                if patient_resources:
                    dates = sorted(date for resource in resources for date in event_dates(resource))
                    patients.append({**info, "patient_ids": [r.get("id") for r in patient_resources],
                                     "resource_counts": dict(sorted(counts.items())),
                                     "earliest_clinical_date": dates[0] if dates else None,
                                     "latest_clinical_date": dates[-1] if dates else None})
            files.append(info)

    manifest = {
        "source_repository": f"https://github.com/{REPOSITORY}",
        "source_commit": COMMIT, "source_url": URL, "github_metadata_url": API_URL,
        "retrieved_or_verified_at": datetime.now(timezone.utc).isoformat(),
        "origin": "Existing sample generated and published by Synthea upstream; not generated locally",
        "archive": {"path": str(archive.relative_to(ROOT)), "bytes": archive.stat().st_size,
                    "sha256": digest(archive), "github_git_blob_sha1": upstream["sha"]},
        "extracted_bytes": expanded_size, "files": files,
    }
    summary = {
        "files": len(files), "patient_bundles": len(patients),
        "patients": sum(len(p["patient_ids"]) for p in patients),
        "unique_patient_ids": len({pid for p in patients for pid in p["patient_ids"]}),
        "bundle_types": dict(bundle_types), "resource_counts": dict(sorted(types.items())),
        "profile_counts": dict(sorted(profiles.items())), "exporter_metadata": exporter_metadata,
        "patient_bundle_bytes": {"min": min(p["bytes"] for p in patients),
                                 "median": statistics.median(p["bytes"] for p in patients),
                                 "max": max(p["bytes"] for p in patients)},
        "patient_bundle_resources": {"min": min(p["resources"] for p in patients),
                                     "median": statistics.median(p["resources"] for p in patients),
                                     "max": max(p["resources"] for p in patients)},
        "date_method": "Range of selected clinical date fields; excludes birthDate and meta.lastUpdated. Not proof of continuous history coverage.",
        "validation_scope": "Pinned GitHub blob, SHA-256, ZIP CRC, JSON parsing, and structural inventory; not full FHIR profile validation.",
    }
    for name, value in (("manifest.json", manifest), ("summary.json", summary),
                        ("patients.json", sorted(patients, key=lambda p: p["resources"], reverse=True))):
        (METADATA / name).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Archive: {archive}; compressed {archive.stat().st_size:,} bytes; extracted {expanded_size:,} bytes")


if __name__ == "__main__":
    main()
