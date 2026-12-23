"""Local model API. No training or random predictions."""
import sys
import os
import threading
from pathlib import Path
from time import perf_counter

import cloudpickle
import cv2
import numpy as np
from flask import Flask, request, jsonify
import preprocessing as pp

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SVM_FILE = MODELS / "shion_svm_poly2_manual_smo_bundle.pkl"
GALLERY = MODELS / "arcface_centroid_gallery.npz"
ONNX = Path(os.environ.get("ARCFACE_ONNX", str(MODELS / "w600k_r50.onnx")))
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024
lock = threading.Lock()
models = {}
errors = {}
# The bundle was exported with cloudpickle on Python 3.13; only load this
# fixed local file from the user's trusted training run, never from HTTP.
try:
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Bundle cloudpickle membutuhkan Python 3.13.")
    with SVM_FILE.open("rb") as file:
        bundle = cloudpickle.load(file)
    pipeline = bundle["pipeline"]
    config = bundle["config"]
    subjects = list(bundle["subjects"])
    if not bundle["closed_set_only"]:
        raise ValueError("Format bundle SVM tidak sesuai.")
    pp.initialize(config, YUNET)
    test = pipeline.decision_function(np.zeros((1, 2404), dtype=np.float32))
    if test.shape != (1, len(subjects)) or not np.isfinite(test).all():
        raise ValueError("Uji pipeline SVM gagal.")
    models["svm-manual-smo"] = True
except Exception as exc:
    errors["svm-manual-smo"] = str(exc)
    print("SVM tidak siap:", exc, flush=True)

try:
    if not ONNX.is_file():
        raise FileNotFoundError("Tambahkan models/w600k_r50.onnx atau jalankan setup_models.py --arcface.")
    if not models.get("svm-manual-smo"):
        raise RuntimeError("Preprocessing bersama belum siap; periksa status SVM.")
    import onnxruntime as ort
    with np.load(GALLERY, allow_pickle=False) as gallery:
        centroids = np.asarray(gallery["centroids"], dtype=np.float32)
        classes = np.asarray(gallery["classes"], dtype=int)
        arc_subjects = list(map(str, gallery["subjects"]))
        mean, std = float(gallery["input_mean"]), float(gallery["input_std"])
    if centroids.shape != (len(classes), 512) or std <= 0 or not np.isfinite(centroids).all():
        raise ValueError("Gallery ArcFace tidak valid.")
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Centroid norm nol.")
    centroids = centroids / norms
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
    meta_in = session.get_inputs()[0]
    if meta_in.type != "tensor(float)" or meta_in.shape[1:] != [3,112,112]:
        raise ValueError("Input ONNX harus float32 NCHW 3×112×112.")
    output_name = session.get_outputs()[0].name
    input_name = meta_in.name
    def embedding(aligned):
        blob = cv2.dnn.blobFromImage(aligned, 1/std, (112,112), (mean,)*3, swapRB=True, crop=False)
        vec = session.run([output_name], {input_name: blob})[0].astype(np.float32).reshape(-1)
        norm = np.linalg.norm(vec)
        if vec.size != 512 or not np.isfinite(vec).all() or norm < 1e-12:
            raise ValueError("Embedding ArcFace tidak valid.")
        return vec / norm
    embedding(np.full((112,112,3),128,dtype=np.uint8))
    models["arcface-r50"] = True
except Exception as exc:
    errors["arcface-r50"] = str(exc)
    print("ArcFace tidak siap:", exc, flush=True)

@app.get("/health")
def health():
    return jsonify(models={key: {"ready": bool(models.get(key)), "reason": errors.get(key)}
                           for key in ("svm-manual-smo", "arcface-r50")},
                   detector="YuNet + Haar fallback" if YUNET.is_file() else "Haar fallback (YuNet belum tersedia)")

@app.post("/predict")
def predict():
    start = perf_counter()
    model = request.form.get("model")
    if model not in ("svm-manual-smo", "arcface-r50"):
        return jsonify(error="Model tidak dikenal."), 400
    if not models.get(model):
        return jsonify(error=errors.get(model, "Model belum siap.")), 503
    file = request.files.get("image")
    if not file:
        return jsonify(error="Tidak ada gambar."), 400
    data = np.frombuffer(file.read(), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        return jsonify(error="Gambar tidak dapat dibaca."), 400
    if frame.shape[0]*frame.shape[1] > 16_000_000:
        return jsonify(error="Resolusi gambar terlalu besar."), 400
    with lock:
        try:
            stages, status = pp.run_preprocessing_v4(frame)
            if stages is None:
                return jsonify(label=None, model=model, detail=status)
            base = {"box": [int(x) for x in stages["bbox"]], "detail": status, "model": model}
            if model == "svm-manual-smo":
                # Use the trained pipeline and manual OVO/SMO itself (no ArcFace).
                feat = pp.extract_hog_rootlbp_features(stages["tantriggs_128"])[None,:]
                scores = pipeline.decision_function(feat)[0]
                vals = {subjects[int(c)]: float(s) for c,s in zip(pipeline.classes_, scores)}
                winner = int(np.argmax(scores))
                result = dict(label=subjects[int(pipeline.classes_[winner])], score=float(scores[winner]),
                              scoreType="ovo", scores=vals, closedSet=True)
            else:
                scores = np.clip(centroids @ embedding(stages["rgb_112_bgr"]), -1, 1)
                winner = int(np.argmax(scores))
                vals = {arc_subjects[int(c)]:float(s) for c,s in zip(classes,scores)}
                result = dict(label=arc_subjects[int(classes[winner])], score=float(scores[winner]),
                              scoreType="cosine", scores=vals, closedSet=False)
            return jsonify(**base, **result, inferenceMs=round((perf_counter()-start)*1000,1))
        except Exception as exc:
            app.logger.exception("Inference error")
            return jsonify(error=f"Inferensi gagal: {exc}"), 500

if __name__ == "__main__":
    print("Status:", health.__name__, models, errors, flush=True)
    app.run(host="127.0.0.1", port=int(os.environ.get("MODEL_PORT", "5000")), threaded=True)
