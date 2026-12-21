"""Package reviewed notebooks/docs/check evidence, never data or model weights."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_phase2_notebooks import BOOKS, MODULES, inline, verify_source_budget


def main():
    report=ROOT/"reports/phase2_release"
    manifest=json.loads((report/"notebook_manifest.json").read_text(encoding="utf-8"))
    checks=json.loads((report/"data_only_notebook_checks.json").read_text(encoding="utf-8"))
    digest=hashlib.sha256("\n\n".join(inline(m) for m in MODULES).encode()).hexdigest()
    if len(checks)!=len(BOOKS) or any(c["status"]!="PASS" or c["runtime_sha256"]!=digest for c in checks):
        raise ValueError("Missing current data-only check evidence")
    for record in manifest:
        path=ROOT/"notebooks"/record["notebook"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError("Notebook changed after generation")
        book=json.loads(path.read_text(encoding="utf-8"));verify_source_budget(book,path.name)
        for cell in book["cells"]:
            if cell["cell_type"]=="code":compile("".join(cell["source"]),path.name,"exec")
    files=[ROOT/"notebooks"/name for name,*_ in BOOKS]
    files += [ROOT/p for p in ("docs/PHASE2_EXECUTION_PLAN.md","docs/HMS_RESEARCH_ROADMAP.md",
        "requirements.txt","pyproject.toml",".gitattributes")]
    files += list((ROOT/"src/hms_eeg").glob("*.py"))
    files += [ROOT/"scripts"/name for name in ("build_competition_notebooks.py","build_phase2_notebooks.py",
        "check_phase2_notebooks.py","freeze_phase2_cv.py","audit_phase2_release.py","package_phase2_release.py")]
    files += [ROOT/"tests/test_phase2.py"]
    for directory in (report,ROOT/"artifacts/hms_phase2",ROOT/"artifacts/hms_competition_v7",
                      ROOT/"reports/hms_research_survey_20261221",ROOT/"artifacts/hms_research_plan"):
        files += [p for p in directory.rglob("*") if p.is_file() and p.suffix not in {".zip",".tmp",".pyc"}]
    files=sorted(set(files))
    hashes={p.relative_to(ROOT).as_posix():{"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size} for p in files}
    output=ROOT/"runs/releases/HMS_phase2_Kaggle_bundle.zip";output.parent.mkdir(parents=True,exist_ok=True)
    start='''HMS PHASE 2 — START HERE

1. Read docs/PHASE2_EXECUTION_PLAN.md (Vietnamese, full Kaggle steps and assignments).
2. Import your notebook from notebooks/ into Kaggle and attach official HMS data.
3. Check mode first; develop for screening; full_train/all only after selection.
4. 07 Tien control; 08 Manh EEG-to-image; 09 Thao CWT; 10 Nhuong sequence.
5. 11 Kien comparison/ensemble; 12 fixed-recipe patient CV; 13 shared EDA.
6. reports/phase2_release/REPORT_STRUCTURE_VI.md contains the report/slide outline.

All phase-2 training uses soft-label KL only. 50s EEG is context for central 10s.
Checkpoint/log/resume/evaluation code is visible in the notebooks.
No trained model, raw EEG, credentials or hidden test labels are included.
Model adaptations are not claimed exact published reproductions or proven SOTA.
Actual GPU training and score must be obtained by running on Kaggle.
'''
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        archive.writestr("START_HERE.txt",start)
        archive.writestr("FILE_MANIFEST.json",json.dumps(hashes,indent=2))
        for p in files:archive.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:raise ValueError("Release ZIP CRC mismatch")
        for name,record in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=record["sha256"]:raise ValueError("Release ZIP hash mismatch")
    print(json.dumps({"archive":str(output),"bytes":output.stat().st_size,"files":len(files)+2,
        "sha256":hashlib.sha256(output.read_bytes()).hexdigest(),"runtime_sha256":digest,"verified":True},indent=2))


if __name__=="__main__":main()
