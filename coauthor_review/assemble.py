"""Package the existing review documents and indexed sources without rerunning analyses."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
MIXED = json.loads((HERE / "mixed_endings.json").read_text(encoding="utf-8"))


def source_bytes(path, digest):
    source = HERE / "sources" / path
    if not source.is_file():
        source = HERE.parent / path
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() == digest:
        return data
    # Git may have converted line endings on checkout.
    lf = data.replace(b"\r\n", b"\n")
    if path in MIXED:
        # The source inventory records the pre-Git bytes, including mixed endings.
        lines = lf.split(b"\n")
        for i in MIXED[path]:
            lines[i] += b"\r"
        original = b"\n".join(lines)
        if hashlib.sha256(original).hexdigest() == digest:
            return original
    for candidate in (lf, lf.replace(b"\n", b"\r\n")):
        if hashlib.sha256(candidate).hexdigest() == digest:
            return candidate
    raise ValueError(f"Source differs from the review snapshot: {path}")


def assemble():
    target = HERE / "Coauthor_review_external.zip"
    with (HERE / "Source_index.csv").open(encoding="utf-8-sig", newline="") as index:
        rows = list(csv.reader(index))[1:]
    if target.exists():
        raise FileExistsError(f"Archive already exists: {target}")
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        try:
            for _, path, _, _, digest, status in rows:
                if status == "Included":
                    archive.writestr("sources/" + path, source_bytes(path, digest))
            for path in ("run_ml_benchmarks.py", "final_controls.py", "standard_methods/evaluation.py",
                         "standard_methods/control_fields.py", "standard_methods/cache_external_vae.py",
                         "standard_methods/reference_controls.py", "standard_methods/controls/README.md"):
                archive.write(HERE.parent / path, path)
            for name in ("Results.pdf", "Reading_copy.pdf", "README.md", "Review.xlsx", "Review_order.md", "Source_index.csv", "real_reference.py", "build_final.py", "compare_rf.py"):
                archive.write(HERE / name, "coauthor_review/" + name)
            for table in sorted((HERE / "tables").glob("*.csv")):
                archive.write(table, "coauthor_review/tables/" + table.name)
            for name in ("comparison.html", "comparison.csv", "README.md", "extract.py", "score.py", "report.py"):
                path = "external_phase2/corrected_schema/" + name
                archive.write(HERE.parent / path, path)
        except Exception:
            archive.close()
            target.unlink()
            raise
    print(target)


if __name__ == "__main__":
    assemble()
