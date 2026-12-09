"""Download the subset of the Panasonic 18650PF dataset used here (about 56 MB) into data/raw.

Every downloaded file is checked to be a MATLAB .mat file. If Mendeley serves a web page instead (for
example a bot check), the file is deleted and the script stops with an error; then download the folders
listed in WANT by hand from the dataset page and place them under data/raw as described in the README ('Run').

Source: P. Kollmeyer, "Panasonic 18650PF Li-ion Battery Data", Mendeley Data, v1 (2018),
doi:10.17632/wykht8y7tg.1, CC BY 4.0.
"""
import json
import subprocess
import sys
from pathlib import Path

DS, VER = "wykht8y7tg", 1
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
WANT = ["Panasonic 18650PF Data", "Panasonic 18650PF Data/25degC/5 pulse disch",
        "Panasonic 18650PF Data/25degC/C20 OCV and 1C discharge tests_start_of_tests",
        "Panasonic 18650PF Data/25degC/Drive cycles", "Panasonic 18650PF Data/10degC/5 pulse test",
        "Panasonic 18650PF Data/0degC/5 pulse", "Panasonic 18650PF Data/10degC Trise"]


def get(url):
    out = subprocess.run(["curl", "-fsS", "-m", "60", "-H", "Accept: application/json", url],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def is_mat(path):
    """MATLAB v5/v7 files start with a text header 'MATLAB 5.0 MAT-file'; v7.3 files are HDF5."""
    with open(path, "rb") as fh:
        head = fh.read(128)
    return head.startswith(b"MATLAB") or head.startswith(b"\x89HDF")


def main():
    folders = get(f"https://data.mendeley.com/public-api/datasets/{DS}/folders/{VER}")
    by_id = {f["id"]: f for f in folders}

    def path(fid):
        parts = []
        while fid in by_id:
            parts.append(by_id[fid]["name"]); fid = by_id[fid].get("parent_id")
        return "/".join(reversed(parts))

    total = 0
    for f in folders:
        p = path(f["id"])
        if p not in WANT:
            continue
        d = ROOT / (p.replace("Panasonic 18650PF Data", "").strip("/").replace(" ", "_") or ".")
        d.mkdir(parents=True, exist_ok=True)
        for x in get(f"https://data.mendeley.com/public-api/datasets/{DS}/files?folder_id={f['id']}&version={VER}"):
            out = d / x["filename"]
            if not out.exists():
                r = subprocess.run(["curl", "-fsSL", "-m", "600", "-o", str(out),
                                    x["content_details"]["download_url"]])
                if r.returncode != 0:
                    out.unlink(missing_ok=True)
                    sys.exit(f"{x['filename']}: download failed (curl exit {r.returncode}; Mendeley may be blocking "
                             "scripted downloads). Download the data by hand; see 'Run' in the README.")
            if out.suffix.lower() == ".mat" and not is_mat(out):
                out.unlink()
                sys.exit(f"{x['filename']}: Mendeley returned a web page, not a .mat file (download blocked). "
                         "Download the data by hand; see 'Run' in the README.")
            total += out.stat().st_size
        print(p)
    print(f"{total / 1e6:.1f} MB in {ROOT}")


if __name__ == "__main__":
    main()
