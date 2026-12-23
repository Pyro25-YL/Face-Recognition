"""Download the exact detector and optionally the original ArcFace model pack."""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

P = Path(__file__).resolve().parent / "models"
P.mkdir(exist_ok=True)
YU = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
ARC = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"
SHA = "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"

def download(url, dest, checksum=None):
    if dest.is_file():
        if not checksum or digest(dest) == checksum:
            return
        dest.unlink()
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        print(f"Mengunduh {dest.name} ...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        if checksum and digest(tmp) != checksum:
            raise ValueError("SHA256 model pack tidak sesuai notebook asli.")
        if tmp.stat().st_size < 100000:
            raise ValueError("Unduhan terlalu kecil / bukan berkas model.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arcface", action="store_true", help="Download buffalo_l model pack; use only if permitted by model licence.")
    args = parser.parse_args()
    try:
        download(YU, P / "face_detection_yunet_2023mar.onnx")
    except Exception as exc:
        print("YuNet belum tersedia; aplikasi memakai Haar fallback:", exc)
    if args.arcface and not (P / "w600k_r50.onnx").is_file():
        pack = P / "buffalo_l.zip"
        download(ARC, pack, SHA)
        dest = P / "w600k_r50.onnx"
        tmp = dest.with_suffix(".onnx.part")
        try:
            with zipfile.ZipFile(pack) as z:
                members = [n for n in z.namelist() if Path(n).name == dest.name]
                if len(members) != 1:
                    raise ValueError("Recognizer tidak ditemukan.")
                with z.open(members[0]) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
            tmp.replace(dest)
            pack.unlink()
        finally:
            tmp.unlink(missing_ok=True)
    print("Selesai. Cek status model pada frontend.")
