"""Inference-only image preprocessing, taken from the original Manual SMO notebook."""
import math
from types import SimpleNamespace
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

CFG = None
yunet_primary = yunet_sensitive = None
CANONICAL_5PT_112 = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)
CANONICAL_5PT_128 = CANONICAL_5PT_112 * (128/112)

def initialize(config, detector_path):
    global CFG, yunet_primary, yunet_sensitive, face_frontal, face_profile, clahe_obj
    CFG = SimpleNamespace(**config)
    if detector_path.is_file():
        yunet_primary = cv2.FaceDetectorYN.create(str(detector_path), "", (320,320), CFG.yunet_score_primary, CFG.yunet_nms_threshold, 5000)
        yunet_sensitive = cv2.FaceDetectorYN.create(str(detector_path), "", (320,320), CFG.yunet_score_fallback, CFG.yunet_nms_threshold, 5000)
    face_frontal = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    face_profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    clahe_obj = cv2.createCLAHE(clipLimit=CFG.clahe_clip_limit, tileGridSize=CFG.clahe_grid_size)

# Koreksi gamma adaptif
def apply_auto_gamma(img_bgr: np.ndarray, target_mean: float = 128.0) -> np.ndarray:
    """Koreksi kecerahan gamma adaptif untuk membantu deteksi pada citra terlalu gelap/silau."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.clip(np.mean(gray), 15.0, 240.0))
    gamma = math.log(target_mean / 255.0) / math.log(mean_val / 255.0)
    gamma = float(np.clip(gamma, 0.45, 2.2))
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_bgr, lut)


# Normalisasi iluminasi Tan-Triggs
def apply_tan_triggs_normalization(
    gray_img: np.ndarray,
    gamma: float = 0.2,
    sigma1: float = 1.0,
    sigma2: float = 2.0,
    alpha: float = 0.1,
    tau: float = 10.0,
) -> np.ndarray:
    """Normalisasi iluminasi Tan & Triggs (2010): Gamma -> DoG -> 2-stage Contrast Equalization."""
    img_f = gray_img.astype(np.float32) / 255.0
    # 1. Koreksi Gamma (memperluas detail bayangan & menekan sorotan terang)
    img_g = np.power(np.maximum(img_f, 1e-6), gamma)

    # 2. Difference of Gaussians (DoG band-pass filter)
    g1 = cv2.GaussianBlur(img_g, (0, 0), sigmaX=sigma1, sigmaY=sigma1, borderType=cv2.BORDER_REPLICATE)
    g2 = cv2.GaussianBlur(img_g, (0, 0), sigmaX=sigma2, sigmaY=sigma2, borderType=cv2.BORDER_REPLICATE)
    dog = g1 - g2

    # 3. Contrast Equalization 2-tahap + kompresi tanh
    denom1 = float(np.power(np.mean(np.power(np.abs(dog), alpha)), 1.0 / alpha)) + 1e-6
    img_eq = dog / denom1
    clipped = np.minimum(tau, np.abs(img_eq))
    denom2 = float(np.power(np.mean(np.power(clipped, alpha)), 1.0 / alpha)) + 1e-6
    img_eq = img_eq / denom2
    img_eq = tau * np.tanh(img_eq / tau)

    # Reskalasi robust ke uint8 [0, 255]
    p_low, p_high = np.percentile(img_eq, (1.0, 99.0))
    if p_high - p_low < 1e-6:
        return np.clip((img_eq - img_eq.min()) / (img_eq.max() - img_eq.min() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    norm = np.clip((img_eq - p_low) / (p_high - p_low), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


# Urutkan lima landmark
def _canonicalize_5pt_order(raw_lm: np.ndarray) -> np.ndarray:
    """Memastikan pasangan mata & sudut mulut terurut kiri->kanan di bidang gambar."""
    lm = raw_lm.astype(np.float32).copy()
    if lm[0, 0] > lm[1, 0]:
        lm[[0, 1]] = lm[[1, 0]]
    if lm[3, 0] > lm[4, 0]:
        lm[[3, 4]] = lm[[4, 3]]
    return lm


# Deteksi wajah dengan YuNet
def detect_face_yunet(
    img_bgr: np.ndarray,
    detector: object,
) -> tuple[tuple[int, int, int, int], np.ndarray, float] | None:
    """Mendeteksi wajah utama menggunakan YuNet -> (bbox, 5_landmarks, confidence_score)."""
    if detector is None:
        return None
    h_img, w_img = img_bgr.shape[:2]
    detector.setInputSize((w_img, h_img))
    _, faces = detector.detect(img_bgr)
    if faces is None or len(faces) == 0:
        return None

    best = max(faces, key=lambda row: float(row[2] * row[3]) * float(row[14]))
    x = max(0, int(round(best[0])))
    y = max(0, int(round(best[1])))
    w = min(w_img - x, max(1, int(round(best[2]))))
    h = min(h_img - y, max(1, int(round(best[3]))))
    raw_lm = np.array(
        [
            [float(best[4]), float(best[5])],
            [float(best[6]), float(best[7])],
            [float(best[8]), float(best[9])],
            [float(best[10]), float(best[11])],
            [float(best[12]), float(best[13])],
        ],
        dtype=np.float32,
    )
    return (x, y, w, h), _canonicalize_5pt_order(raw_lm), float(best[14])


# Deteksi cadangan dengan Haar Cascade
def detect_face_haar_fallback(img_bgr: np.ndarray) -> tuple[tuple[int, int, int, int] | None, str]:
    """Cadangan deteksi wajah Haar Cascade Frontal & Profile L/R."""
    gray_norm = clahe_obj.apply(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    h_img, w_img = gray_norm.shape[:2]

    for det_name, cascade, is_flip in (
        ("Haar-Frontal", face_frontal, False),
        ("Haar-Profile-L", face_profile, False),
        ("Haar-Profile-R", face_profile, True),
    ):
        src = cv2.flip(gray_norm, 1) if is_flip else gray_norm
        boxes = cascade.detectMultiScale(src, scaleFactor=1.1, minNeighbors=3, minSize=(45, 45))
        if len(boxes) > 0:
            x, y, w, h = max(boxes, key=lambda r: int(r[2] * r[3]))
            if is_flip:
                x = w_img - x - w
            return (int(x), int(y), int(w), int(h)), det_name
    return None, "Gagal"


# Alignment wajah dengan transformasi similarity
def align_face_5pt_similarity(
    img_bgr: np.ndarray,
    landmarks: np.ndarray,
    dst_template: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray | None:
    """Transformasi kesebangunan 4-DoF (rotasi, skala seragam, translasi) memakai 5 landmark."""
    mat, _ = cv2.estimateAffinePartial2D(landmarks, dst_template, method=cv2.LMEDS)
    if mat is None:
        return None
    scale_est = math.hypot(float(mat[0, 0]), float(mat[0, 1]))
    if not (0.05 <= scale_est <= 20.0):
        return None
    return cv2.warpAffine(
        img_bgr,
        mat,
        output_size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


# Pipeline deteksi dan prapemrosesan satu foto
def run_preprocessing_v4(img_bgr: np.ndarray) -> tuple[dict[str, object] | None, str]:
    """Menjalankan prapemrosesan V4: YuNet bertingkat -> 5-Pt Similarity Align -> RGB 112 + TanTriggs 128 + CLAHE 128."""
    bbox: tuple[int, int, int, int] | None = None
    landmarks: np.ndarray | None = None
    det_score = 0.0
    det_mode = "Gagal"

    res = detect_face_yunet(img_bgr, yunet_primary)
    if res is not None:
        bbox, landmarks, det_score = res
        det_mode = "YuNet"
    else:
        gamma_bgr = apply_auto_gamma(img_bgr)
        res_sens = detect_face_yunet(gamma_bgr, yunet_sensitive)
        if res_sens is not None:
            bbox, landmarks, det_score = res_sens
            det_mode = "YuNet-Gamma-Sens"
        elif CFG.use_haar_fallback:
            bbox, det_mode = detect_face_haar_fallback(gamma_bgr)
            det_score = 0.50 if bbox is not None else 0.0

    if bbox is None:
        return None, "Wajah tidak terdeteksi"

    aligned_128_bgr = None
    aligned_112_bgr = None
    align_method = "5pt-Similarity"

    if landmarks is not None:
        aligned_128_bgr = align_face_5pt_similarity(img_bgr, landmarks, CANONICAL_5PT_128, CFG.svm_image_size)
        aligned_112_bgr = align_face_5pt_similarity(img_bgr, landmarks, CANONICAL_5PT_112, CFG.sface_image_size)

    # Fallback jika Haar atau matriks afina degenerat: tight crop wajah (tanpa pelebaran latar)
    if aligned_128_bgr is None or aligned_112_bgr is None:
        x, y, w, h = bbox
        tight = img_bgr[y : y + h, x : x + w]
        if tight.size == 0:
            return None, "Crop kosong"
        aligned_128_bgr = cv2.resize(tight, CFG.svm_image_size, interpolation=cv2.INTER_AREA)
        aligned_112_bgr = cv2.resize(tight, CFG.sface_image_size, interpolation=cv2.INTER_AREA)
        align_method = "Tight-Crop-Fallback"

    gray_128 = cv2.cvtColor(aligned_128_bgr, cv2.COLOR_BGR2GRAY)
    tantriggs_128 = apply_tan_triggs_normalization(
        gray_128,
        gamma=CFG.tt_gamma,
        sigma1=CFG.tt_sigma1,
        sigma2=CFG.tt_sigma2,
        alpha=CFG.tt_alpha,
        tau=CFG.tt_tau,
    )
    clahe_128 = clahe_obj.apply(gray_128)

    stages: dict[str, object] = {
        "bbox": bbox,
        "landmarks": landmarks,
        "det_mode": det_mode,
        "det_score": det_score,
        "align_method": align_method,
        "rgb_112_bgr": aligned_112_bgr,
        "aligned_128_bgr": aligned_128_bgr,
        "gray_128": gray_128,
        "tantriggs_128": tantriggs_128,
        "clahe_128": clahe_128,
    }
    status = f"{det_mode} ({det_score:.2f}) | {align_method}"
    return stages, status


# Ekstraksi fitur HOG
def extract_hog_features(gray_img: np.ndarray) -> np.ndarray:
    """Ekstraksi HOG 1764 dimensi."""
    hog_feat = hog(
        gray_img,
        orientations=CFG.hog_orientations,
        pixels_per_cell=CFG.hog_pixels_per_cell,
        cells_per_block=CFG.hog_cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return hog_feat


# Ekstraksi fitur Root-LBP
def extract_rootlbp_features(gray_img: np.ndarray) -> np.ndarray:
    """Ekstraksi Spatial Root-LBP 8×8 (640 dimensi)."""
    lbp_map = local_binary_pattern(
        gray_img,
        P=CFG.lbp_points,
        R=CFG.lbp_radius,
        method="uniform",
    )
    n_bins = CFG.lbp_points + 2
    grid_h, grid_w = CFG.lbp_grid_shape
    cell_h = gray_img.shape[0] // grid_h
    cell_w = gray_img.shape[1] // grid_w

    lbp_hists: list[np.ndarray] = []
    for r in range(grid_h):
        for c in range(grid_w):
            patch = lbp_map[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            hist, _ = np.histogram(patch.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
            hist = hist.astype(np.float32)
            hist /= float(hist.sum()) + 1e-7
            # Transformasi Hellinger (Root-LBP) agar distribusi histogram lebih diskriminatif
            lbp_hists.append(np.sqrt(hist))

    lbp_feat = np.concatenate(lbp_hists, axis=0)
    return lbp_feat


# Gabungkan HOG + Root-LBP
def extract_hog_rootlbp_features(gray_img: np.ndarray) -> np.ndarray:
    """Gabungkan HOG 1764 dan Root-LBP 640 menjadi 2404 fitur."""
    if gray_img.shape != CFG.svm_image_size:
        gray_img = cv2.resize(gray_img, CFG.svm_image_size, interpolation=cv2.INTER_AREA)
    return np.concatenate([extract_hog_features(gray_img), extract_rootlbp_features(gray_img)], axis=0)
