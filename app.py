import os
# Configure CPU threads before imports to prevent PyTorch/PaddlePaddle thread thrashing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import re
import cv2
import time
import uuid
import shutil
import threading
import atexit
import sys
import ctypes
import numpy as np
from ruamel.yaml import YAML
yaml = YAML()
yaml.preserve_quotes = True
import logging
from logging.handlers import RotatingFileHandler

# --- Initialization: Config & Logging ---
os.makedirs("logs", exist_ok=True)
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
log_file = "logs/ssp_app.log"
file_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
file_handler.setFormatter(log_formatter)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)

logger = logging.getLogger("SSP_App")
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

class StreamToLogger(object):
    def __init__(self, logger, log_level=logging.INFO):
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ''
    def write(self, buf):
        for line in buf.rstrip().splitlines():
            self.logger.log(self.log_level, line.rstrip())
    def flush(self):
        pass

logging.raiseExceptions = False
sys.stdout = StreamToLogger(logger, logging.INFO)
sys.stderr = StreamToLogger(logger, logging.ERROR)

# Load Configuration
CONFIG_PATH = "config.yaml"
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        APP_CONFIG = yaml.load(f) or {}
    logger.info("Loaded configuration from config.yaml")
else:
    APP_CONFIG = {}
    logger.warning("config.yaml not found, using default values.")

# Def config defaults
OCR_CONF_THRESHOLD = APP_CONFIG.get("ai", {}).get("ocr_confidence_threshold", 0.20)
OCR_FALLBACK_TIMEOUT = APP_CONFIG.get("ai", {}).get("ocr_fallback_timeout", 3.5)
MODEL_PATH = APP_CONFIG.get("ai", {}).get("model_path", "SSP_Fuel_lid_V5.pt")
RETENTION_DAYS = APP_CONFIG.get("storage", {}).get("retention_days", 30)


# --- IKapC SDK Integration ---
IKapLib_dir = r"C:\Program Files\I-TEK OptoElectronics\IKapLibrary\Examples\Python\IKapLib"
if IKapLib_dir not in sys.path:
    sys.path.append(IKapLib_dir)

try:
    import IKapC
    import IKapCDef
    sdk_available = True
except ImportError:
    print("IKapC SDK not found!")
    sdk_available = False
import torch
import functools
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
import torch
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify
import logging
werkzeug_log = logging.getLogger('werkzeug')
werkzeug_log.setLevel(logging.ERROR)
import urllib.request as _urllib_req
import urllib.error
import base64 as _base64
import json as _json

class _PaddleOCRClient:
    """HTTP client that calls the paddleocr_server.py microservice (py -3.12)."""
    PADDLE_URL = "http://127.0.0.1:5001/ocr"

    def __init__(self, *args, **kwargs):
        pass

    def predict_crop(self, img_bgr):
        """Send a BGR crop to the PaddleOCR server, returns list of {rec_text, rec_score}."""
        try:
            _, buf = cv2.imencode('.png', img_bgr)
            b64 = _base64.b64encode(buf).decode()
            payload = _json.dumps({"image": b64}).encode()
            req = _urllib_req.Request(self.PADDLE_URL, data=payload,
                                      headers={'Content-Type': 'application/json'})
            resp = _urllib_req.urlopen(req, timeout=15)  # Increased to 5 to give back-side crops more time
            raw_data = resp.read()
            data = _json.loads(raw_data)
            results = data.get("results", [])
            
            print(f"\n[OCR RESPONSE]")
            print(f"HTTP status = {resp.status}")
            print(f"raw response = {raw_data.decode('utf-8', errors='ignore')}")
            print(f"recognized texts = {[r.get('rec_text') for r in results]}\n")
            
            if results:
                return results
            else:
                print(f"[OCR ERROR] PaddleOCR returned no usable text")
                return []
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode('utf-8')
            except Exception:
                err_body = str(e)
            logger.info(f"raw response = {e} - Body: {err_body}")
            logger.info(f"recognized texts = []")
            logger.error(f"[OCR ERROR] PaddleOCR request failed: {e} - {err_body}")
            return []
        except Exception as e:
            logger.info(f"raw response = {e}")
            logger.info(f"recognized texts = []")
            logger.error(f"[OCR ERROR] PaddleOCR request failed: {e}")
            return []

PaddleOCR = _PaddleOCRClient

from ultralytics import YOLO

# Limit PyTorch CPU threads
torch.set_num_threads(1)

# Import report generator
from generate_report import create_inspection_report

app = Flask(__name__, template_folder='.', static_folder='.', static_url_path='')

# -------------------------------
# Configuration & Global States
# -------------------------------
PART_MODELS = {
    "CIRCLE": {
        "path": APP_CONFIG.get("ai", {}).get("models", {}).get("circle", "SSP_Circle_4D_5D_model.pt"),
        "model": None,
        "front_classes": ["circle_front", "cricle_front"],
        "back_classes": ["circle_back", "cricle_back"],
        "display_name": "CIRCLE"
    },
    "POLYGEN": {
        "path": APP_CONFIG.get("ai", {}).get("models", {}).get("polygen", "SSP_polygen_model.pt"),
        "model": None,
        "front_classes": ["polygen_front", "polygon_front"],
        "back_classes": ["polygen_back", "polygon_back"],
        "display_name": "POLYGON"
    },
    "RECTANGLE": {
        "path": APP_CONFIG.get("ai", {}).get("models", {}).get("rectangle", "SSP_SU2I_BN7I_FuelDoor_model.pt"),
        "model": None,
        "front_classes": ["front"],
        "back_classes": ["back"],
        "display_name": "RECTANGLE"
    }
}
DEFECT_CLASSES = {
    "dent", "bulge", "line_mark", "damage", "flange_cut", "forming_damage",
    "hole_missing", "hole_spec_error", "leg_bend", "scrap_mark",
    "flange_bend", "catchplug_bend", "catchplug_wide"
}
BACK_ONLY_DEFECT_CLASSES = {"leg_bend", "flange_bend", "flange_cut", "catchplug_bend", "catchplug_wide"}
SUB_FEATURE_CLASSES = {"holes", "serial", "serial_area", "catch_plug", "lwd", "lwb", "su2i", "wide"}
RECT_BACK_FEATURE_CLASSES = {"back", "serial", "serial_area", "holes", "catch_plug", "catchplug_bend", "catchplug_wide", "lwd", "lwb", "su2i", "wide"}

def format_detection_label(class_name):
    """Formats a raw lowercase YOLO class name for display on video overlays."""
    if class_name in {"lwd", "lwb"}:
        return "LWB"
    if class_name == "su2i":
        return "SU2I"
    return (
        class_name.replace("cricle", "circle")
        .replace("polygen", "polygon")
        .replace("catchplug", "catch_plug")
        .replace("_", " ")
        .title()
    )
ACTIVE_MODEL_KEY = "AUTO"
MODEL_PATH = "SSP_polygen_model.pt"
YOLO_MODEL = None
OCR_ENGINE = None

# -------------------------------
# SU21 / LWB Distance Gauge (Rectangle Model Only)
# -------------------------------
SU21_GAUGE = None
try:
    from su21_gauge import RectangleDistanceGauge
    SU21_GAUGE = RectangleDistanceGauge()
    print(f"Rectangle Distance Gauge loaded successfully ({list(SU21_GAUGE.gauges.keys())}).")
except Exception as e:
    print(f"Failed to load Rectangle Distance Gauge: {e}")

current_distance_overlay = None

# -------------------------------
# Detection Thresholds (adjust here)
# -------------------------------
YOLO_CONF_THRESHOLD = APP_CONFIG.get("ai", {}).get("default_yolo_confidence", 0.15)
CLASS_CONF_THRESHOLDS = APP_CONFIG.get("ai", {}).get("class_confidences", {})
YOLO_IMGSZ = int(APP_CONFIG.get("ai", {}).get("imgsz", 1024))
# ROI Side Tolerance: % of frame width the bounding box can stick out on left/right before alarm
# 0 = any edge touch triggers, higher = more tolerance. Adjustable live via UI.
ROI_SIDE_TOLERANCE_PCT = APP_CONFIG.get("ai", {}).get("roi_side_tolerance_pct", 0)
MOCK_BBOX_PCT = None  # Format: [x1_pct, y1_pct, x2_pct, y2_pct]
  # Minimum YOLO confidence (0.0 - 1.0). Lower = more detections, Higher = stricter.

# Global lock for thread safety (using RLock to prevent self-deadlocks on nested acquisitions)
lock = threading.RLock()

# Global variables for processing state
stream_source = 0  # Default to Webcam
is_processing = False
video_cap = None

# Daily cycle count tracking
cycle_count = 1
last_date_str = datetime.now().strftime("%Y-%m-%d")

# Current cycle tracking states
current_cycle = {
    "status": "Awaiting camera connection",
    "cycle_number": "#001",
    "step1_status": "Pending",  # Waiting for Fuel Door
    "step2_status": "Pending",  # Front Side Captured
    "step3_status": "Pending",  # Back Side Captured
    "serial": "------",
    "confidence": "- -",
    "result": "Awaiting analysis...",
    "holes_count": 0,
    "defects": [],
    "vote_1": "- - - - - -",
    "vote_2": "- - - - - -",
    "vote_3": "- - - - - -",
    "instruction": "WAITING FOR DOOR",
    "instruction_color": "blue",
    "part_type": "AUTO",
    "locked_part_type": None,
    "gauge_distance": None
}

active_cycle_data = {
    "temp_folder": None,
    "front_path": None,
    "back_path": None,
    "serial_number": None,
    "ocr_confidence": 0.0,
    "processing_thread_active": False,
    "ocr_thread_active": False,
    "defects_detected": set(),
    "locked_front_defects": set(),
    "max_holes_detected": 0,
    "serial_votes": [],  # List of dicts: {"text": "123456", "confidence": 92.5}
    "back_frames_count": 0,
    "front_frames_count": 0,
    "serial_frames_count": 0,
    "frames_since_last_ocr_crop": 10,
    "state": "WAITING_FRONT",
    "distance_measurement": None,
    "distance_overlay_drawn": False,
    "latest_back_frame": None,
    "front_box_center": None,
    "back_box_center": None,
    "remove_frames_count": 0,
    "back_confirmed_frames": 0,
    "no_panel_frames_count": 0,  # Tracks consecutive frames with sub-features but no front/back panel
    "ocr_start_time": None,  # Timestamp when CHECKING_OCR state began (for timeout)
    "front_type": None,
    "defect_frame_path": None,  # Path to annotated frame saved when first defect is detected on front
    "locked_model_key": None,
    "rect_variant": None,
    "circle_variant": None,
    "rect_no_variant_frames": 0,
    "shape_votes": {},
    "front_missing_frames": 0,
    "orb_override_key": None,
    "orb_override_count": 0,
    "dist_ng_streak": 0,
    "dist_history": [],
    "stable_dist_mm": None,
    "dist_last_model": None,
    "dist_last_center": None,
    "dist_hold_frames": 0,
    "report_distance_measurement": None,
    "report_distance_frame": None,
    "clean_back_raw": None,
    "plug_fail_streak": 0,
    "plug_fail_start_time": None,
    "plug_fail_reason": None,
    "plug_fail_last_center": None
}

# Global placeholders for decoupled streaming speedup
latest_raw_frame = None
current_detections = []
latest_annotated_frame = None

# -------------------------------
# Initialization Helper
# -------------------------------
def init_models():
    global PART_MODELS, YOLO_MODEL, OCR_ENGINE, SU21_GAUGE
    if SU21_GAUGE is None:
        try:
            from su21_gauge import RectangleDistanceGauge
            SU21_GAUGE = RectangleDistanceGauge()
            print("Rectangle Distance Gauge initialized in init_models.")
        except Exception as e:
            print(f"Warning: Could not initialize Rectangle Distance Gauge: {e}")
    for key, pinfo in PART_MODELS.items():
        if pinfo["model"] is None:
            m_path = pinfo["path"]
            if os.path.exists(m_path):
                print(f"Loading YOLO Model for {key} ({m_path})...")
                pinfo["model"] = YOLO(m_path)
            else:
                print(f"Warning: Model file {m_path} not found for {key}!")
    if YOLO_MODEL is None and PART_MODELS["POLYGEN"]["model"] is not None:
        YOLO_MODEL = PART_MODELS["POLYGEN"]["model"]
    if OCR_ENGINE is None:
        print("Loading PaddleOCR Engine...")
        has_gpu = torch.cuda.is_available()
        print(f"System GPU Acceleration Available (YOLO): {has_gpu}")
        OCR_ENGINE = PaddleOCR(
            use_textline_orientation=False,
            lang="en",
            use_gpu=False
        )
    print("All Models Initialized.")

_FAST_ORB_LOCK = threading.Lock()
_FAST_ORB_STATE = None

def _gauge_key_to_model_key(gauge_key):
    k = str(gauge_key).upper()
    if k.startswith("CIRCLE"):
        return "CIRCLE"
    if k in ("AI3", "POLYGEN", "POLYGON"):
        return "POLYGEN"
    return "RECTANGLE"

def _get_fast_orb_state():
    """Builds and caches downscaled (800px) ORB descriptors for back-panel model identification."""
    global _FAST_ORB_STATE
    with _FAST_ORB_LOCK:
        if _FAST_ORB_STATE is not None:
            return _FAST_ORB_STATE
        if SU21_GAUGE is None or not getattr(SU21_GAUGE, "gauges", None):
            return None
        target_w = 480
        orb = cv2.ORB_create(500)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        ref_db = {}
        for gkey, gauge in SU21_GAUGE.gauges.items():
            sc = target_w / float(gauge.w)
            th = int(round(gauge.h * sc))
            small_gray = cv2.resize(gauge.ref_gray, (target_w, th), interpolation=cv2.INTER_AREA)
            mask = np.zeros_like(small_gray)
            rx, ry, rw, rh = gauge.cfg["part_roi"]
            mask[int(ry * sc):int((ry + rh) * sc), int(rx * sc):int((rx + rw) * sc)] = 255
            kp, des = orb.detectAndCompute(small_gray, mask)
            if des is not None and len(kp) > 0:
                ref_db[gkey] = (_gauge_key_to_model_key(gkey), kp, des)
        if not ref_db:
            return None
        _FAST_ORB_STATE = (target_w, orb, bf, ref_db)
        return _FAST_ORB_STATE

def _match_back_part_orb(img, min_inliers=16, min_margin=5):
    """
    Identifies back-side part model ('CIRCLE', 'POLYGEN', 'RECTANGLE') via fast downscaled ORB matching
    against calibrated back-panel references. Returns None when frame is front-side or ambiguous.
    """
    if img is None:
        return None
    state = _get_fast_orb_state()
    if state is None:
        return None
    target_w, orb, bf, ref_db = state
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    th = max(1, int(round(h * (target_w / float(w)))))
    small = cv2.resize(gray, (target_w, th), interpolation=cv2.INTER_AREA)
    small = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(small)
    with _FAST_ORB_LOCK:
        kp, des = orb.detectAndCompute(small, None)
        if des is None or len(kp) < 15:
            return None
        by_group = {"CIRCLE": 0, "POLYGEN": 0, "RECTANGLE": 0}
        for _, (mkey, rkp, rdes) in ref_db.items():
            good = [
                m for m, n in (p for p in bf.knnMatch(rdes, des, k=2) if len(p) == 2)
                if m.distance < 0.85 * n.distance
            ]
            if len(good) < 4:
                continue
            src = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([rkp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
            score = int(inl.sum()) if (M is not None and inl is not None) else 0
            if score > by_group[mkey]:
                by_group[mkey] = score
    best_key = max(by_group, key=by_group.get)
    best_score = by_group[best_key]
    other_max = max(v for k, v in by_group.items() if k != best_key)
    if best_score >= min_inliers and best_score >= other_max + min_margin:
        return best_key
    return None

def get_fueldoor_geometry(img, use_orb=True):
    """
    Analyzes physical shape and bounding box of the metal fuel door flap on blue tray.
    Uses contour geometry for front panels and fast ORB back-panel reference matching when
    back-side hinge brackets distort the silhouette aspect ratio.
    Returns: (shape, bbox, metal_contour_area)
    where shape in ['CIRCLE', 'POLYGEN', 'RECTANGLE', 'UNKNOWN']
    bbox is (x, y, w, h) in original image coordinates, or None if not found.
    """
    if img is None:
        return 'UNKNOWN', None, 0
    h0, w0 = img.shape[:2]
    if h0 <= 0 or w0 <= 0:
        return 'UNKNOWN', None, 0
    sc = min(1.0, 640.0 / float(w0))
    im = cv2.resize(img, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else img
    h, w = im.shape[:2]
    total_area = w * h
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    # Mask blue foam tray
    blue = cv2.inRange(hsv, (90, 40, 20), (135, 255, 255))
    part = cv2.bitwise_not(blue)
    k5 = np.ones((5, 5), np.uint8)
    part = cv2.morphologyEx(part, cv2.MORPH_OPEN, k5)
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, k5)
    cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 'UNKNOWN', None, 0
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < total_area * 0.05:
        return 'UNKNOWN', None, 0

    # Isolate metal flap from dark steel hinge (threshold 65 preserves dimly lit rectangle edges)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    metal = cv2.inRange(gray, 65, 255) & part
    metal = cv2.morphologyEx(metal, cv2.MORPH_OPEN, k5)
    mcnts, _ = cv2.findContours(metal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not mcnts:
        return 'UNKNOWN', None, 0
    mc = max(mcnts, key=cv2.contourArea)
    m_area_s = cv2.contourArea(mc)
    if m_area_s < total_area * 0.03:
        return 'UNKNOWN', None, 0

    gx_s, gy_s, gw_s, gh_s = cv2.boundingRect(mc)
    gx = int(round(gx_s / sc))
    gy = int(round(gy_s / sc))
    gw = int(round(gw_s / sc))
    gh = int(round(gh_s / sc))
    m_area = m_area_s / (sc * sc)

    rect = cv2.minAreaRect(mc)
    (rw, rh) = rect[1]
    dim_max = max(rw, rh)
    dim_min = min(rw, rh) + 1e-5
    aspect = dim_max / dim_min

    _, radius = cv2.minEnclosingCircle(mc)
    circ_cov = m_area_s / (np.pi * radius * radius + 1e-5)

    # 1. Unambiguous Circle Front fast-path (no ORB needed)
    if aspect <= 1.10 and circ_cov >= 0.85:
        return 'CIRCLE', (gx, gy, gw, gh), m_area

    # 2. Back-side panels carry a bright hinge bracket that elongates aspect ratio and
    # makes Circle Back overlap Polygon Front (and Polygon Back overlap Rectangle Front).
    # Resolve back panels reliably with fast ORB reference matching.
    if use_orb:
        orb_shape = _match_back_part_orb(img)
        if orb_shape is not None:
            return orb_shape, (gx, gy, gw, gh), m_area

    # 3. Geometric fallback for front panels (and uncalibrated back frames)
    if aspect <= 1.14 and circ_cov >= 0.75:
        shape = 'CIRCLE'
    elif aspect >= 1.26:
        shape = 'RECTANGLE'
    else:
        shape = 'POLYGEN'

    return shape, (gx, gy, gw, gh), m_area

def detect_fueldoor_shape(img):
    """
    Analyzes physical shape of the metal fuel door flap on blue tray.
    Uses minAreaRect to be 100% rotation invariant.
    Returns: 'CIRCLE', 'POLYGEN', 'RECTANGLE', or 'UNKNOWN'
    """
    shape, _, _ = get_fueldoor_geometry(img)
    return shape

# -------------------------------
# Asynchronous Background Processing
# -------------------------------
def has_part(roi_bgr, blue_thresh, metal_min_ratio, laplacian_min):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    total = h * w
    if total == 0:
        return False

    # Blue foam tray range - widened to catch darker shadows
    blue_lower = np.array([90, 40, 20])
    blue_upper = np.array([140, 255, 255])
    blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
    blue_ratio = cv2.countNonZero(blue_mask) / total

    # Metallic gray part range - updated to include bright white specular highlights
    gray_lower = np.array([0, 0, 50])
    gray_upper = np.array([180, 60, 255])
    gray_mask = cv2.inRange(hsv, gray_lower, gray_upper)
    gray_ratio = cv2.countNonZero(gray_mask) / total

    # If the region has enough gray/white, it is definitely the metal part.
    if gray_ratio >= metal_min_ratio:
        return True

    # If it lacks gray/white and is predominantly blue, it is the empty tray.
    if blue_ratio > blue_thresh:
        return False

    # Default to True to avoid incorrectly filtering out a part due to weird lighting
    return True

def run_ocr_on_crop(crop_rgb):
    """Try OCR on a crop in all 4 rotations. Returns (text, confidence) or (None, 0)."""
    rotations = [None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE]
    best_text = None
    best_conf = 0.0

    for rot in rotations:
        img = cv2.rotate(crop_rgb, rot) if rot is not None else crop_rgb
        try:
            results = OCR_ENGINE.predict_crop(img)
        except Exception as e:
            print(f"[OCR Error] Prediction failed on rotation {rot}: {e}")
            continue
        
        if not results:
            continue
            
        for res in results:
            text = res.get("rec_text", "")
            conf = res.get("rec_score", 0.0)
            
            # Character substitutions for metallic/laser etched serials
            text_sub = text.strip().upper()
            text_sub = (text_sub.replace('O','0').replace('I','1').replace('L','1')
                        .replace('S','5').replace('Z','2').replace('B','8')
                        .replace('G','6').replace('T','7').replace('H','4'))
            clean_text = re.sub(r"\D", "", text_sub)
            
            print(f"\n[OCR VALIDATION]")
            print(f"raw text = {text}")
            print(f"cleaned text = {clean_text}")
            
            if not clean_text:
                print(f"accepted/rejected = rejected")
                print(f"reason = No digits found after cleaning\n")
            elif len(clean_text) != 6:
                print(f"accepted/rejected = rejected")
                print(f"reason = Cleaned text length {len(clean_text)} is not exactly 6 digits\n")
            else:
                if float(conf) > best_conf:
                    print(f"accepted/rejected = accepted")
                    print(f"reason = Valid length ({len(clean_text)}) and higher confidence ({conf} > {best_conf})\n")
                    best_text = clean_text
                    best_conf = float(conf)
                else:
                    print(f"accepted/rejected = rejected")
                    print(f"reason = Valid length but confidence ({conf}) not higher than best ({best_conf})\n")
                    
        # If we already found a very high-confidence result, stop trying rotations
        if best_text and best_conf >= 0.88:
            break

    if not best_text:
        print(f"[OCR ERROR] OCR text rejected by serial validation")

    return best_text, best_conf * 100 if best_text else 0.0
# -------------------------------
# Asynchronous Background Processing
# -------------------------------
def process_ocr_async(crop_img, temp_folder, crop_num, c_data):
    """PaddleOCR processing running on a separate thread."""
    global current_cycle, active_cycle_data
    try:
        # Save crop for records
        if temp_folder is not None:
            crops_dir = os.path.join(temp_folder, "crops")
            os.makedirs(crops_dir, exist_ok=True)
            crop_path = os.path.join(crops_dir, f"serial_crop_{crop_num}.jpg")
            cv2.imwrite(crop_path, crop_img)
            logger.info(f"[OCR Thread] Saved crop {crop_num}")
        else:
            logger.info(f"[OCR Thread] Skipping crop {crop_num} save (temp_folder is None)")

        # The OCR client's imencode expects BGR, so do not convert to RGB
        detected_serial, confidence = run_ocr_on_crop(crop_img)

        if detected_serial:
            with lock:
                c_data["serial_votes"].append({
                    "text": detected_serial,
                    "confidence": confidence
                })
                
                logger.info(f"\n[OCR VOTE]")
                logger.info(f"text = {detected_serial}")
                logger.info(f"confidence = {confidence:.1f}%")
                logger.info(f"vote count = {len(c_data['serial_votes'])}\n")

                is_active = (c_data is active_cycle_data)

                # Show result in UI immediately if active
                if is_active:
                    current_cycle["serial"] = detected_serial
                    current_cycle["confidence"] = f"{confidence:.1f}%"

                votes = c_data["serial_votes"]
                if len(votes) >= 1 and is_active:
                    current_cycle["vote_1"] = f"{votes[-1]['text']} ({votes[-1]['confidence']:.1f}%)"
                if len(votes) >= 2 and is_active:
                    current_cycle["vote_2"] = f"{votes[-2]['text']} ({votes[-2]['confidence']:.1f}%)"
                if len(votes) >= 3 and is_active:
                    current_cycle["vote_3"] = f"{votes[-3]['text']} ({votes[-3]['confidence']:.1f}%)"

                logger.info(f"[OCR Thread] Crop {crop_num}: {detected_serial} ({confidence:.1f}%)")

                from collections import Counter
                texts = [v["text"] for v in votes]
                counter = Counter(texts)
                most_common_text, count = counter.most_common(1)[0]
                winning_votes = [v for v in votes if v["text"] == most_common_text]
                max_winning_conf = max(v["confidence"] for v in winning_votes)

                # Finalize if 2 matching votes OR any single read with >= 70% confidence
                if count >= 2 or max_winning_conf >= 20.0:
                    final_serial = most_common_text
                    final_conf = max_winning_conf  # use best confidence

                    c_data["serial_number"] = final_serial
                    c_data["ocr_confidence"] = final_conf
                    
                    logger.info(f"\n[OCR FINAL]")
                    logger.info(f"serial_number = {final_serial}")
                    logger.info(f"confidence = {final_conf:.1f}%\n")
                    
                    if is_active:
                        current_cycle["serial"] = final_serial
                        current_cycle["confidence"] = f"{final_conf:.2f}%"
                        if current_cycle["status"].startswith("Finished Cycle"):
                            current_cycle["status"] = "Finished Cycle for " + final_serial

                        current_cycle["vote_1"] = f"{final_serial} ({winning_votes[0]['confidence']:.1f}%)"
                        if len(winning_votes) >= 2:
                            current_cycle["vote_2"] = f"{winning_votes[1]['text']} ({winning_votes[1]['confidence']:.1f}%)"
                        if len(winning_votes) >= 3:
                            current_cycle["vote_3"] = f"{winning_votes[2]['text']} ({winning_votes[2]['confidence']:.1f}%)"

                    # Immediately capture back image and turn Step 3 to OK so UI updates without delay
                    if c_data.get("temp_folder") and not c_data.get("back_path"):
                        back_img = None
                        if c_data.get("latest_back_frame") is not None:
                            back_img = c_data["latest_back_frame"].copy()
                        elif latest_raw_frame is not None:
                            back_img = latest_raw_frame.copy()

                        if back_img is not None:
                            c_data["clean_back_raw"] = back_img.copy()
                            back_file = os.path.join(c_data["temp_folder"], "back.jpg")
                            cv2.imwrite(back_file, back_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            c_data["back_path"] = back_file

                    # Record serial and update UI Step 3 OK.
                    # Do NOT force WAITING_REMOVE or call check_and_finalize_cycle here.
                    # Cycle stays in WAITING_BACK to allow continuous distance stabilization and live inspection
                    # until the part is taken outside (none detected) or a new front panel is placed.
                    c_data["serial_number"] = final_serial
                    c_data["ocr_confidence"] = final_conf
                    if is_active or current_cycle.get("serial") == final_serial:
                        current_cycle["serial"] = final_serial
                        current_cycle["confidence"] = f"{final_conf:.2f}%"
                        current_cycle["step3_status"] = "OK"

                    logger.info(f"[OCR Thread] Confirmed: {final_serial} ({final_conf:.1f}%). Part remains in WAITING_BACK for distance gauge stabilization & removal.")
        else:
            logger.info(f"[OCR Thread] Crop {crop_num}: no valid 6-digit serial found")
    except Exception as e:
        logger.error(f"[OCR Thread] Error crop {crop_num}: {e}")
    finally:
        with lock:
            c_data["ocr_thread_active"] = False

def finalize_report_and_rename(c_data):
    """Generates report and renames temp folder async to avoid thread dependencies."""
    global current_cycle, active_cycle_data, cycle_count, last_date_str
    try:
        with lock:
            c_data["finalize_started"] = True
            if c_data is active_cycle_data:
                current_cycle["instruction"] = "CHECKING SERIAL..."
                current_cycle["instruction_color"] = "blue"
                current_cycle["status"] = "Reading Serial Number..."
        
        # Wait for OCR to finish reading serial (up to configured timeout)
        ocr_wait_start = time.time()
        while time.time() - ocr_wait_start < OCR_FALLBACK_TIMEOUT:
            with lock:
                if c_data["serial_number"] is not None:
                    logger.info(f"[Finalize] OCR ready: {c_data['serial_number']}")
                    break
                # Check if any votes came in while waiting
                if c_data["serial_votes"] and not c_data["ocr_thread_active"]:
                    best_vote = max(c_data["serial_votes"], key=lambda v: v["confidence"])
                    c_data["serial_number"] = best_vote["text"]
                    c_data["ocr_confidence"] = best_vote["confidence"]
                    if c_data is active_cycle_data:
                        current_cycle["serial"] = best_vote["text"]
                        current_cycle["confidence"] = f"{best_vote['confidence']:.1f}%"
                    logger.info(f"[Finalize] Using best OCR vote: {best_vote['text']} ({best_vote['confidence']:.1f}%)")
                    break
            time.sleep(0.3)
        
        # Last resort: if OCR still has nothing after waiting
        with lock:
            if c_data["serial_number"] is None:
                if c_data["serial_votes"]:
                    best_vote = max(c_data["serial_votes"], key=lambda v: v["confidence"])
                    c_data["serial_number"] = best_vote["text"]
                    c_data["ocr_confidence"] = best_vote["confidence"]
                    if c_data is active_cycle_data:
                        current_cycle["serial"] = best_vote["text"]
                        current_cycle["confidence"] = f"{best_vote['confidence']:.1f}%"
                    logger.info(f"[Finalize] Late OCR vote: {best_vote['text']} ({best_vote['confidence']:.1f}%)")
                else:
                    c_data["serial_number"] = "serial_missing"
                    c_data["ocr_confidence"] = 0.0
                    logger.info(f"[Finalize] No OCR result after {OCR_FALLBACK_TIMEOUT}s wait, using serial_missing")

        # Feature: Recheck if serial is missing
        is_missing = False
        with lock:
            if active_cycle_data["serial_number"] == "serial_missing":
                is_missing = True

        if is_missing:
            with lock:
                current_cycle["instruction"] = "RECHECKING SERIAL..."
                current_cycle["instruction_color"] = "red"
                current_cycle["status"] = "Confirming Missing Serial..."
                # Reset start time so fallback logic triggers again if needed
                active_cycle_data["ocr_start_time"] = time.time()
                active_cycle_data["serial_number"] = None

            # Wait another 10 seconds for recheck
            recheck_wait_start = time.time()
            while time.time() - recheck_wait_start < 5.0:
                with lock:
                    if active_cycle_data["serial_number"] is not None and active_cycle_data["serial_number"] != "serial_missing":
                        break
                    if active_cycle_data["serial_votes"] and not active_cycle_data["ocr_thread_active"]:
                        best_vote = max(active_cycle_data["serial_votes"], key=lambda v: v["confidence"])
                        active_cycle_data["serial_number"] = best_vote["text"]
                        active_cycle_data["ocr_confidence"] = best_vote["confidence"]
                        current_cycle["serial"] = best_vote["text"]
                        current_cycle["confidence"] = f"{best_vote['confidence']:.1f}%"
                        break
                time.sleep(0.3)

            with lock:
                if c_data.get("serial_number") is None:
                    c_data["serial_number"] = "serial_missing"
                    c_data["ocr_confidence"] = 0.0
                    if c_data is active_cycle_data:
                        current_cycle["serial"] = "serial_missing"
                        current_cycle["confidence"] = "0.0%"
                    print("[Finalize] Recheck completed: Still serial_missing")
                else:
                    print(f"[Finalize] Recheck succeeded: {c_data['serial_number']}")

        # Read defects and verify holes to determine PASS/FAIL early
        with lock:
            if c_data.get("max_holes_detected", 0) < 2:
                c_data.setdefault("defects_detected", set()).add("holes_missing")
            if c_data.get("serial_number") == "serial_missing":
                c_data.setdefault("defects_detected", set()).add("serial_missing")

            # Distance measurement and distance defects apply to RECTANGLE (SU21/LWB), POLYGEN (AI3), and CIRCLE
            part_key = str(c_data.get("locked_model_key") or current_cycle.get("part_type") or "").upper()
            is_gauge_cycle = part_key in ("RECTANGLE", "POLYGEN", "POLYGON", "CIRCLE")
            if not is_gauge_cycle:
                c_data.setdefault("defects_detected", set()).discard("distance_out_of_spec")
                c_data.setdefault("defects_detected", set()).discard("distance_ng")
                c_data["distance_measurement"] = None
                c_data["report_distance_measurement"] = None
            else:
                dm = c_data.get("distance_measurement") or c_data.get("report_distance_measurement")
                if dm and dm.get("is_valid"):
                    c_data["distance_measurement"] = dm
                    if dm.get("status") == "NG":
                        c_data.setdefault("defects_detected", set()).add("distance_out_of_spec")
                    else:
                        c_data.setdefault("defects_detected", set()).discard("distance_out_of_spec")
                        c_data.setdefault("defects_detected", set()).discard("distance_ng")
                elif c_data.get("plug_fail_streak", 0) >= 2:
                    existing_defs = c_data.setdefault("defects_detected", set())
                    if "catch_plug_bend" not in existing_defs and "catch_plug_misaligned" not in existing_defs:
                        existing_defs.add(c_data.get("plug_fail_reason") or "catch_plug_bend")

            c_data.setdefault("defects_detected", set()).update(c_data.get("locked_front_defects", ()))
            defects = list(c_data.get("defects_detected", []))
            if c_data is active_cycle_data:
                current_cycle["defects"] = defects
        status = "FAIL" if defects else "PASS"

        # Now that we have the final serial number and pass/fail status, instruct operator
        with lock:
            if c_data is active_cycle_data:
                if status == "PASS":
                    current_cycle["instruction"] = "OK - REMOVE THE PLATE"
                    current_cycle["instruction_color"] = "green"
                else:
                    current_cycle["instruction"] = "NG - REMOVE THE PLATE"
                    current_cycle["instruction_color"] = "red"
                current_cycle["status"] = "Saving report..."
        
        temp_dir = c_data.get("temp_folder")
        serial = c_data.get("serial_number")
        front = c_data.get("front_path")
        back = c_data.get("back_path")
        conf = c_data.get("ocr_confidence", 0.0)
        defect_frame = c_data.get("defect_frame_path")  # Annotated frame with defect markings
        
        # Check folder structure and resolve if serial folder already exists
        today_str = datetime.now().strftime("%Y-%m-%d")
        day_dir = os.path.join("fuel_door_data", today_str)
        os.makedirs(day_dir, exist_ok=True)
        
        timestamp_str = datetime.now().strftime("%H%M%S")
        
        if serial == "serial_missing":
            folder_name = f"serial_missing - {timestamp_str}"
        else:
            base_serial = serial
            base_path = os.path.join(day_dir, base_serial)
            if os.path.exists(base_path):
                # Same serial exists! Use timestamp for folder, images, and report
                folder_name = f"{base_serial}_{timestamp_str}"
            else:
                folder_name = base_serial
                
        if status == "FAIL":
            folder_name = f"defect_{folder_name}"

        print(f"[Finalize Thread] Building report for Serial: {serial} in {temp_dir} with status: {status}")

        # Path of the report within the temp folder matching the folder_name
        temp_report_path = os.path.join(temp_dir, f"{folder_name}.pdf")

        # Ensure back image and dedicated distance image have clean single distance overlay before building PDF
        dm_final = c_data.get("distance_measurement") or c_data.get("report_distance_measurement")
        if is_gauge_cycle and dm_final and dm_final.get("is_valid") and not c_data.get("distance_overlay_drawn") and SU21_GAUGE is not None:
            _stamp_final_distance_overlay(c_data)

        # Create report PDF in a separate process to avoid GIL lag
        import subprocess, json, sys
        dist_meta = None
        if is_gauge_cycle and dm_final and dm_final.get("is_valid"):
            dm = dm_final
            dist_meta = {
                "model_name": str(dm.get("model_name", "SU21")),
                "mm": float(dm["mm"]) if dm.get("mm") is not None else None,
                "dev": float(dm["dev"]) if dm.get("dev") is not None else None,
                "status": str(dm.get("status", "")),
                "nominal_mm": float(dm.get("nominal_mm", 140.769)),
                "tolerance_mm": float(dm.get("tolerance_mm", 1.0))
            }

        report_kwargs = {
            "serial_number": serial,
            "model_name": c_data.get("locked_model_key") or "Fuel Door",
            "status": status,
            "date_str": datetime.now().strftime("%Y-%m-%d"),
            "time_str": datetime.now().strftime("%H:%M:%S"),
            "traceability_id": f"TRC{folder_name}",
            "front_image_path": front,
            "back_image_path": back,
            "ocr_serial": serial,
            "confidence": conf,
            "defects": defects,
            "defect_image_path": defect_frame,
            "output_path": temp_report_path,
            "distance_data": dist_meta
        }
        subprocess.run([sys.executable, "run_report.py", json.dumps(report_kwargs)])

        # Final destination path
        final_dir = os.path.join(day_dir, folder_name)
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)  # Clean if exists (unlikely with HHMMSS suffix)

        # Rename directory from temp to final folder name
        os.rename(temp_dir, final_dir)
        print(f"[Finalize Thread] Successfully moved and finalized folder to: {final_dir}")

        # Rename the images inside the final directory to match the target folder name
        try:
            # folder_name already has 'defect_' prefix if failed
            old_front_path = os.path.join(final_dir, "front.jpg")
            new_front_path = os.path.join(final_dir, f"{folder_name}_front.jpg")
            if os.path.exists(old_front_path):
                os.rename(old_front_path, new_front_path)

            old_back_path = os.path.join(final_dir, "back.jpg")
            new_back_path = os.path.join(final_dir, f"{folder_name}_back.jpg")
            if os.path.exists(old_back_path):
                os.rename(old_back_path, new_back_path)

            # Rename annotated defect frame if it exists
            old_defect_path = os.path.join(final_dir, "defect_frame.jpg")
            new_defect_path = os.path.join(final_dir, f"{folder_name}_defect.jpg")
            if os.path.exists(old_defect_path):
                os.rename(old_defect_path, new_defect_path)
                print(f"[Finalize Thread] Renamed defect frame to: {folder_name}_defect.jpg")

            # Rename distance-annotated frame if it exists
            old_dist_path = os.path.join(final_dir, "dist_frame.jpg")
            new_dist_path = os.path.join(final_dir, f"{folder_name}_dist.jpg")
            if os.path.exists(old_dist_path):
                os.rename(old_dist_path, new_dist_path)
                print(f"[Finalize Thread] Renamed distance frame to: {folder_name}_dist.jpg")
            
            print(f"[Finalize Thread] Renamed images to match folder name: {folder_name}")
        except Exception as rename_err:
            print(f"[Finalize Thread] Error renaming images: {rename_err}")


        with lock:
            # Check and increment cycle count daily
            if today_str != last_date_str:
                last_date_str = today_str
                cycle_count = 1
            else:
                cycle_count += 1

            if c_data is active_cycle_data:
                current_cycle["result"] = status
                current_cycle["status"] = "Finished Cycle for " + serial
                if status == "PASS":
                    current_cycle["instruction"] = "OK - REMOVE THE PLATE"
                    current_cycle["instruction_color"] = "green"
                else:
                    current_cycle["instruction"] = "NG - REMOVE THE PLATE"
                    current_cycle["instruction_color"] = "red"

    except Exception as e:
        print(f"[Finalize Thread] Error: {e}")

def _stamp_final_distance_overlay(c_data):
    """Draws latest stabilized distance overlay cleanly onto an unannotated back frame before report generation."""
    try:
        if SU21_GAUGE is None:
            return
        dm = c_data.get("distance_measurement") or c_data.get("report_distance_measurement")
        if not dm or not dm.get("is_valid"):
            return
        c_data["distance_measurement"] = dm
        back_file = c_data.get("back_path")
        temp_dir = c_data.get("temp_folder")

        base_img = c_data.get("report_distance_frame")
        if base_img is None:
            base_img = c_data.get("clean_back_raw")
        if base_img is None and back_file and os.path.exists(back_file) and not c_data.get("distance_overlay_drawn"):
            base_img = cv2.imread(back_file)

        if base_img is not None:
            dist_img = base_img.copy()
            SU21_GAUGE.draw_overlay(dist_img, dm, scale=1.0)
            if back_file:
                cv2.imwrite(back_file, dist_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if temp_dir and os.path.exists(temp_dir):
                dist_file = os.path.join(temp_dir, "dist_frame.jpg")
                cv2.imwrite(dist_file, dist_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            c_data["distance_overlay_drawn"] = True
            logger.info(f"[Distance Gauge] Stamped final stabilized measurement ({dm.get('mm', 0):.2f} mm) on {back_file}")
    except Exception as e:
        logger.error(f"[Distance Gauge] Error stamping final distance overlay: {e}")

def check_and_finalize_cycle(c_data):
    """Verifies if front and back have been captured, then triggers finalization."""
    if (c_data.get("front_path") and 
        c_data.get("back_path") and 
        not c_data.get("processing_thread_active")):
        
        c_data["processing_thread_active"] = True
        threading.Thread(target=finalize_report_and_rename, args=(c_data,), daemon=True).start()

def _reset_plug_fail_state(c_data, clear_defects=False):
    """Resets debounced catch-plug failure tracking and optionally clears its alarms."""
    c_data["plug_fail_streak"] = 0
    c_data["plug_fail_start_time"] = None
    c_data["plug_fail_reason"] = None
    c_data["plug_fail_last_center"] = None
    c_data["plug_fail_logged"] = False
    if clear_defects and "defects_detected" in c_data:
        c_data["defects_detected"].discard("catch_plug_misaligned")
        c_data["defects_detected"].discard("catch_plug_bend")


def reset_cycle_state():
    global current_cycle, active_cycle_data, cycle_count, current_distance_overlay
    with lock:
        current_distance_overlay = None
        current_cycle["gauge_distance"] = None
        current_cycle["status"] = "Waiting for Fuel Door"
        current_cycle["cycle_number"] = f"#{cycle_count:03d}"
        current_cycle["step1_status"] = "Pending"
        current_cycle["step2_status"] = "Pending"
        current_cycle["step3_status"] = "Pending"
        current_cycle["serial"] = "------"
        current_cycle["confidence"] = "- -"
        current_cycle["result"] = "Awaiting analysis..."
        current_cycle["holes_count"] = 0
        current_cycle["defects"] = []
        current_cycle["vote_1"] = "- - - - - -"
        current_cycle["vote_2"] = "- - - - - -"
        current_cycle["vote_3"] = "- - - - - -"
        current_cycle["instruction"] = "WAITING FOR DOOR"
        current_cycle["instruction_color"] = "blue"
        current_cycle["part_type"] = ACTIVE_MODEL_KEY
        current_cycle["locked_part_type"] = None if ACTIVE_MODEL_KEY == "AUTO" else ACTIVE_MODEL_KEY
        
        active_cycle_data = {
            "temp_folder": None,
            "front_path": None,
            "back_path": None,
            "serial_number": None,
            "ocr_confidence": 0.0,
            "processing_thread_active": False,
            "ocr_thread_active": False,
            "defects_detected": set(),
            "locked_front_defects": set(),
            "max_holes_detected": 0,
            "serial_votes": [],
            "back_frames_count": 0,
            "front_frames_count": 0,
            "serial_frames_count": 0,
            "frames_since_last_ocr_crop": 10,
            "state": "WAITING_FRONT",
            "front_box_center": None,
            "back_box_center": None,
            "front_first_seen_time": None,
            "back_first_seen_time": None,
            "remove_frames_count": 0,
            "back_confirmed_frames": 0,
            "no_panel_frames_count": 0,
            "ocr_start_time": None,
            "front_type": None,  # "standard", "circle", or "polygen"
            "defect_frame_path": None,  # Path to annotated frame saved when first defect is detected on front
            "distance_measurement": None,
            "distance_overlay_drawn": False,
            "latest_back_frame": None,
            "locked_model_key": None if ACTIVE_MODEL_KEY == "AUTO" else ACTIVE_MODEL_KEY,
            "rect_variant": None,
            "circle_variant": None,
            "rect_no_variant_frames": 0,
            "shape_votes": {},
            "front_missing_frames": 0,
            "orb_override_key": None,
            "orb_override_count": 0,
            "dist_ng_streak": 0,
            "dist_history": [],
            "stable_dist_mm": None,
            "dist_last_model": None,
            "dist_last_center": None,
            "dist_hold_frames": 0,
            "report_distance_measurement": None,
            "report_distance_frame": None,
            "clean_back_raw": None,
            "plug_fail_streak": 0,
            "plug_fail_start_time": None,
            "plug_fail_reason": None,
            "plug_fail_last_center": None
        }

# -------------------------------
# Background Video Processing Loop (RTSP/File Grabber & Annotator)
# -------------------------------
class CameraStreamer:
    def __init__(self):
        self.m_hDev = ctypes.c_void_p(None)
        self.m_hStream = ctypes.c_void_p(None)
        self.m_hBufferConvert = ctypes.c_void_p(None)
        self.m_isNeedConvert = ctypes.c_bool(False)
        self.latest_frame = None
        
        # Actual pixel format read back from camera after configuration
        self.actual_pixel_format = ""
        # Camera dimensions read back after configuration
        self.cam_width = 0
        self.cam_height = 0
        # Counter for one-time diagnostic logging from callback
        self._diag_frame_count = 0
        
        # Callbacks must be preserved to prevent garbage collection!
        self.EndOfFrameProc = None
        self.lock = threading.Lock()
        
        self.is_connected = False
        self.last_error_msg = ""
        
        if sdk_available:
            res = IKapC.ItkManInitialize()
            if res != IKapCDef.ITKSTATUS_OK:
                self.last_error_msg = f"Failed to initialize IKap SDK: {res}"
                print(self.last_error_msg)

    def scan_cameras(self):
        if not sdk_available:
            return []
        res, numCameras = IKapC.ItkManGetDeviceCount()
        if res != IKapCDef.ITKSTATUS_OK or numCameras == 0:
            return []
        
        cams = []
        for i in range(numCameras):
            res, devInfo = IKapC.ItkManGetDeviceInfo(i)
            if res == IKapCDef.ITKSTATUS_OK:
                cams.append({
                    "id": i,
                    "model": devInfo.FullName.decode('utf-8', errors='ignore') if devInfo.FullName else "Unknown",
                    "vendor": devInfo.VendorName.decode('utf-8', errors='ignore') if devInfo.VendorName else "I-TEK",
                    "display_name": devInfo.UserDefinedName.decode('utf-8', errors='ignore') if devInfo.UserDefinedName else f"Cam{i}"
                })
        return cams

    def connect(self, index=0, exposure=None, gain=None, gamma=None, pixel_format=None, trigger_mode=None):
        if not sdk_available:
            self.last_error_msg = "SDK unavailable."
            return False
            
        if self.is_connected or (self.m_hDev and self.m_hDev.value != 0):
            # Protect connect() against a partially opened previous connection
            self.disconnect()
            
        print("\n--- DIAGNOSTIC: I-TEK SDK DEVICE OPENING ---")
        
        # 1. Device Enumeration Result
        res, numCameras = IKapC.ItkManGetDeviceCount()
        print(f"DIAGNOSTIC: ItkManGetDeviceCount result code: {res}, Detected cameras: {numCameras}")
        print(f"DIAGNOSTIC: Attempting to open device index: {index}")
        
        # Initialize GigE specific info if applicable
        res, devInfo = IKapC.ItkManGetDeviceInfo(index)
        print(f"DIAGNOSTIC: ItkManGetDeviceInfo result code: {res}")
        if res == IKapCDef.ITKSTATUS_OK:
            dev_class = devInfo.DeviceClass.decode('utf-8', errors='ignore') if devInfo.DeviceClass else "Unknown"
            dev_name = devInfo.FullName.decode('utf-8', errors='ignore') if devInfo.FullName else "Unknown"
            dev_sn = devInfo.SerialNumber.decode('utf-8', errors='ignore') if devInfo.SerialNumber else "Unknown"
            print(f"DIAGNOSTIC: Device Info - Class: {dev_class}, Name: {dev_name}, SN: {dev_sn}")
            if devInfo.DeviceClass in [b'GigEVision', b'USB3Vision', b'GenTL']:
                gige_res, gigeInfo = IKapC.ItkManGetGigEDeviceInfo(index)
                print(f"DIAGNOSTIC: ItkManGetGigEDeviceInfo result code: {gige_res}")

        # Open device
        access_mode = IKapCDef.ITKDEV_VAL_ACCESS_MODE_EXCLUSIVE
        print(f"DIAGNOSTIC: Calling ItkDevOpen with access_mode={access_mode} (EXCLUSIVE)")
        res, self.m_hDev = IKapC.ItkDevOpen(index, access_mode)
        print(f"DIAGNOSTIC: Exact ItkDevOpen return code: {res}")
        print(f"DIAGNOSTIC: Device handle returned: {self.m_hDev}")
        
        if res != IKapCDef.ITKSTATUS_OK or not self.m_hDev or self.m_hDev.value == 0:
            self.last_error_msg = f"Failed to open device. SDK error code: {res}"
            print(self.last_error_msg)
            print("--- DIAGNOSTIC END ---\n")
            return False
            
        print("--- DIAGNOSTIC END ---\n")

        # --- Read current PixelFormat BEFORE any changes ---
        try:
            res, pf_before = IKapC.ItkDevToString(self.m_hDev, b"PixelFormat")
            pf_before_str = pf_before.decode('utf-8', errors='ignore') if isinstance(pf_before, bytes) else str(pf_before)
            print(f"PIXEL FORMAT (before config): {pf_before_str}")
        except Exception as e:
            pf_before_str = "unknown"
            print(f"Could not read PixelFormat before config: {e}")

        # --- Apply Camera Features ---
        if exposure is None:
            exposure = APP_CONFIG.get("camera", {}).get("gige", {}).get("exposure", None)
            
        if exposure is not None:
            try:
                IKapC.ItkDevSetDouble(self.m_hDev, b"ExposureTime", float(exposure))
                print(f"Applied ExposureTime: {exposure}")
            except Exception as e:
                print(f"Failed to set ExposureTime: {e}")

        if gain is None:
            gain = APP_CONFIG.get("camera", {}).get("gige", {}).get("gain", None)

        if gain is not None:
            try:
                IKapC.ItkDevSetDouble(self.m_hDev, b"Gain", float(gain))
                print(f"Applied Gain: {gain}")
            except Exception as e:
                print(f"Failed to set Gain: {e}")

        if gamma is not None:
            try:
                IKapC.ItkDevSetDouble(self.m_hDev, b"Gamma", float(gamma))
                print(f"Applied Gamma: {gamma}")
            except Exception as e:
                print(f"Failed to set Gamma: {e}")

        # --- PixelFormat configuration ---
        # UA5MEAGV-50C supports: BayerRG8, Mono8 (does NOT support BGR8/RGB8).
        # For color output, BayerRG8 is the correct native format.
        # SDK ItkBufferConvert will demosaic Bayer -> BGR888.
        if not pixel_format:
            pixel_format = APP_CONFIG.get("camera", {}).get("gige", {}).get("pixel_format", "BayerRG8")
            
        if pixel_format:
            try:
                res = IKapC.ItkDevFromString(self.m_hDev, b"PixelFormat", pixel_format.encode('utf-8'))
                if res == IKapCDef.ITKSTATUS_OK:
                    print(f"Applied PixelFormat: {pixel_format}")
                else:
                    print(f"Failed to set PixelFormat {pixel_format} (result={res}), keeping current")
            except Exception as e:
                print(f"Failed to set PixelFormat {pixel_format}: {e}")

        if trigger_mode:
            try:
                IKapC.ItkDevFromString(self.m_hDev, b"TriggerMode", trigger_mode.encode('utf-8'))
                print(f"Applied TriggerMode: {trigger_mode}")
            except Exception as e:
                print(f"Failed to set TriggerMode: {e}")

        # --- Read back ACTUAL PixelFormat after configuration ---
        try:
            res, pf_after = IKapC.ItkDevToString(self.m_hDev, b"PixelFormat")
            self.actual_pixel_format = pf_after.decode('utf-8', errors='ignore') if isinstance(pf_after, bytes) else str(pf_after)
        except Exception as e:
            self.actual_pixel_format = pf_before_str
            print(f"Could not read PixelFormat after config: {e}")

        # Read camera dimensions
        try:
            res, w_str = IKapC.ItkDevToString(self.m_hDev, b"Width")
            w_val = w_str.decode('utf-8', errors='ignore') if isinstance(w_str, bytes) else str(w_str)
            self.cam_width = int(w_val)
        except Exception:
            self.cam_width = 0
        try:
            res, h_str = IKapC.ItkDevToString(self.m_hDev, b"Height")
            h_val = h_str.decode('utf-8', errors='ignore') if isinstance(h_str, bytes) else str(h_str)
            self.cam_height = int(h_val)
        except Exception:
            self.cam_height = 0

        print(f"\n{'='*60}")
        print(f"  CAMERA CONFIGURATION SUMMARY")
        print(f"{'='*60}")
        print(f"  PIXEL FORMAT (actual): {self.actual_pixel_format}")
        print(f"  WIDTH:                 {self.cam_width}")
        print(f"  HEIGHT:                {self.cam_height}")
        print(f"{'='*60}\n")
        # -----------------------------

        # Create stream
        res, self.m_hStream = IKapC.ItkDevAllocStreamEx(self.m_hDev, 0, 5) # 5 buffers
        if res != IKapCDef.ITKSTATUS_OK:
            self.last_error_msg = "Failed to allocate stream."
            return False

        # --- Allocate conversion buffer for Bayer->BGR demosaicing ---
        # For BayerRG8 (or any Bayer format), we need the SDK to convert to BGR888.
        # Allocate at actual camera dimensions so the SDK has a properly sized destination.
        bayer_formats = ["BayerRG8", "BayerBG8", "BayerGR8", "BayerGB8",
                         "BayerRG10", "BayerBG10", "BayerGR10", "BayerGB10",
                         "BayerRG12", "BayerBG12", "BayerGR12", "BayerGB12"]
        if self.actual_pixel_format in bayer_formats and self.cam_width > 0 and self.cam_height > 0:
            res, self.m_hBufferConvert = IKapC.ItkBufferNew(
                self.cam_width, self.cam_height,
                IKapCDef.ITKBUFFER_VAL_FORMAT_BGR888
            )
            print(f"Allocated BGR888 conversion buffer ({self.cam_width}x{self.cam_height}): result={res}")
        else:
            self.m_hBufferConvert = ctypes.c_void_p(None)
            print(f"No conversion buffer needed (format={self.actual_pixel_format})")

        # Stream config
        xferMode = ctypes.c_uint32(IKapCDef.ITKSTREAM_VAL_TRANSFER_MODE_SYNCHRONOUS_WITH_PROTECT)
        startMode = ctypes.c_uint32(IKapCDef.ITKSTREAM_VAL_START_MODE_NON_BLOCK)
        IKapC.ItkStreamSetPrm(self.m_hStream, IKapCDef.ITKSTREAM_PRM_START_MODE, startMode)
        IKapC.ItkStreamSetPrm(self.m_hStream, IKapCDef.ITKSTREAM_PRM_TRANSFER_MODE, xferMode)

        # Get first buffer to check convert
        res, hBuffer = IKapC.ItkStreamGetBuffer(self.m_hStream, 0)
        res, self.m_isNeedConvert = IKapC.ItkBufferNeedAutoConvert(hBuffer)

        # Reset diagnostic frame counter
        self._diag_frame_count = 0

        # Register Callback
        self.EndOfFrameProc = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(self.cbOnEndOfFrameProc)
        IKapC.ItkStreamRegisterCallback(self.m_hStream, IKapCDef.ITKSTREAM_VAL_EVENT_TYPE_END_OF_FRAME, self.EndOfFrameProc, ctypes.c_void_p(None))
        
        # Start
        res = IKapC.ItkStreamStart(self.m_hStream, 0)
        if res == IKapCDef.ITKSTATUS_OK:
            self.is_connected = True
            self.last_error_msg = ""
            print("Successfully connected to IKap GigE Camera via IKapC.")
            return True
        else:
            self.last_error_msg = "Failed to start stream."
            return False
            
    def cbOnEndOfFrameProc(self, pParam):
        res, hBuffer = IKapC.ItkStreamGetCurrentBuffer(self.m_hStream)
        if res != IKapCDef.ITKSTATUS_OK:
            return
            
        res, bufferInfo = IKapC.ItkBufferGetInfo(hBuffer)
        if bufferInfo.State != IKapCDef.ITKBUFFER_VAL_STATE_FULL and bufferInfo.State != IKapCDef.ITKBUFFER_VAL_STATE_UNCOMPLETED:
            return

        img_w = bufferInfo.ImageWidth
        img_h = bufferInfo.ImageHeight
        img_size = bufferInfo.ImageSize
        pix_fmt = self.actual_pixel_format

        # --- One-time diagnostic logging for first frame ---
        diag_first = False
        if self._diag_frame_count == 0:
            self._diag_frame_count = 1
            diag_first = True
            print(f"\n{'='*60}")
            print(f"  FIRST FRAME DIAGNOSTIC (from callback)")
            print(f"{'='*60}")
            print(f"  PIXEL FORMAT:     {pix_fmt}")
            print(f"  BUFFER ImageWidth:  {img_w}")
            print(f"  BUFFER ImageHeight: {img_h}")
            print(f"  BUFFER ImageSize:   {img_size}")
            print(f"  BUFFER TotalSize:   {bufferInfo.TotalSize}")
            print(f"  BUFFER PixelFormat: {bufferInfo.PixelFormat}")
            print(f"  BUFFER PixelDepth:  {bufferInfo.ImagePixelDepth}")

        # --- Format-aware frame conversion ---
        pix_fmt_upper = pix_fmt.upper()

        if pix_fmt_upper.startswith("BAYER"):
            # Bayer format: use SDK ItkBufferConvert to demosaic to BGR888
            if self.m_hBufferConvert and self.m_hBufferConvert.value:
                cres = IKapC.ItkBufferConvert(
                    hBuffer, self.m_hBufferConvert,
                    IKapCDef.ITKBUFFER_VAL_FORMAT_BGR888,
                    IKapCDef.ITKBUFFER_VAL_CONVERT_OPTION_AUTO_FORMAT
                )
                if cres == IKapCDef.ITKSTATUS_OK:
                    res2, convNp = IKapC.ItkBufferToNumPy(self.m_hBufferConvert)
                    if res2 == IKapCDef.ITKSTATUS_OK and convNp is not None:
                        # Reshape 1D to 3D if needed
                        if len(convNp.shape) == 1:
                            convNp = convNp.reshape((img_h, img_w, 3))
                        with self.lock:
                            self.latest_frame = convNp.copy()
                        if diag_first:
                            print(f"  SDK CONVERT:      SUCCESS (BGR888)")
                            print(f"  OUTPUT SHAPE:     {convNp.shape}")
                            print(f"  OUTPUT DTYPE:     {convNp.dtype}")
                            print(f"{'='*60}\n")
                        return
                    else:
                        if diag_first:
                            print(f"  SDK CONVERT:      NumPy extraction failed (res={res2})")
                else:
                    if diag_first:
                        print(f"  SDK CONVERT:      FAILED (result={cres})")

            # Fallback: use OpenCV Bayer demosaicing
            res3, rawNp = IKapC.ItkBufferToNumPy(hBuffer)
            if res3 == IKapCDef.ITKSTATUS_OK and rawNp is not None:
                # Reshape raw 1D to 2D (Bayer is 1 byte per pixel)
                if len(rawNp.shape) == 1:
                    if rawNp.size == img_w * img_h:
                        rawNp = rawNp.reshape((img_h, img_w))
                    else:
                        # Handle stride/padding: use stride = img_size // img_h
                        stride = img_size // img_h if img_h > 0 else img_w
                        rawNp = rawNp[:stride * img_h].reshape((img_h, stride))
                        if stride > img_w:
                            rawNp = rawNp[:, :img_w]

                # Select correct Bayer conversion code
                bayer_map = {
                    "BAYERRG8":  cv2.COLOR_BayerRG2BGR,
                    "BAYERBG8":  cv2.COLOR_BayerBG2BGR,
                    "BAYERGR8":  cv2.COLOR_BayerGR2BGR,
                    "BAYERGB8":  cv2.COLOR_BayerGB2BGR,
                    "BAYERRG10": cv2.COLOR_BayerRG2BGR,
                    "BAYERBG10": cv2.COLOR_BayerBG2BGR,
                    "BAYERGR10": cv2.COLOR_BayerGR2BGR,
                    "BAYERGB10": cv2.COLOR_BayerGB2BGR,
                    "BAYERRG12": cv2.COLOR_BayerRG2BGR,
                    "BAYERBG12": cv2.COLOR_BayerBG2BGR,
                    "BAYERGR12": cv2.COLOR_BayerGR2BGR,
                    "BAYERGB12": cv2.COLOR_BayerGB2BGR,
                }
                cvt_code = bayer_map.get(pix_fmt_upper, cv2.COLOR_BayerRG2BGR)
                bgr_frame = cv2.cvtColor(rawNp, cvt_code)

                with self.lock:
                    self.latest_frame = bgr_frame
                if diag_first:
                    print(f"  OPENCV BAYER:     Used {pix_fmt_upper} -> BGR")
                    print(f"  RAW SHAPE:        {rawNp.shape}")
                    print(f"  OUTPUT SHAPE:     {bgr_frame.shape}")
                    print(f"  OUTPUT DTYPE:     {bgr_frame.dtype}")
                    print(f"{'='*60}\n")
                    # Save diagnostic frames
                    try:
                        cv2.imwrite("diag_raw_bayer.png", rawNp)
                        cv2.imwrite("diag_bgr_result.png", bgr_frame)
                        print("  Saved diag_raw_bayer.png and diag_bgr_result.png")
                    except Exception:
                        pass
                return

        elif pix_fmt_upper == "MONO8":
            # Monochrome: get raw and convert to 3-channel BGR for pipeline compatibility
            res3, rawNp = IKapC.ItkBufferToNumPy(hBuffer)
            if res3 == IKapCDef.ITKSTATUS_OK and rawNp is not None:
                if len(rawNp.shape) == 1:
                    if rawNp.size == img_w * img_h:
                        rawNp = rawNp.reshape((img_h, img_w))
                    else:
                        stride = img_size // img_h if img_h > 0 else img_w
                        rawNp = rawNp[:stride * img_h].reshape((img_h, stride))
                        if stride > img_w:
                            rawNp = rawNp[:, :img_w]
                # Convert gray to BGR so the rest of the pipeline gets H x W x 3
                bgr_frame = cv2.cvtColor(rawNp, cv2.COLOR_GRAY2BGR)
                with self.lock:
                    self.latest_frame = bgr_frame
                if diag_first:
                    print(f"  MONO8:            gray -> BGR")
                    print(f"  RAW SHAPE:        {rawNp.shape}")
                    print(f"  OUTPUT SHAPE:     {bgr_frame.shape}")
                    print(f"{'='*60}\n")
                return

        elif pix_fmt_upper in ("BGR8", "BGR24"):
            # Already BGR: use directly
            res3, rawNp = IKapC.ItkBufferToNumPy(hBuffer)
            if res3 == IKapCDef.ITKSTATUS_OK and rawNp is not None:
                if len(rawNp.shape) == 1:
                    rawNp = rawNp.reshape((img_h, img_w, 3))
                with self.lock:
                    self.latest_frame = rawNp.copy()
                if diag_first:
                    print(f"  BGR8:             direct copy")
                    print(f"  OUTPUT SHAPE:     {rawNp.shape}")
                    print(f"{'='*60}\n")
                return

        elif pix_fmt_upper == "RGB8":
            # RGB -> BGR
            res3, rawNp = IKapC.ItkBufferToNumPy(hBuffer)
            if res3 == IKapCDef.ITKSTATUS_OK and rawNp is not None:
                if len(rawNp.shape) == 1:
                    rawNp = rawNp.reshape((img_h, img_w, 3))
                bgr_frame = cv2.cvtColor(rawNp, cv2.COLOR_RGB2BGR)
                with self.lock:
                    self.latest_frame = bgr_frame
                if diag_first:
                    print(f"  RGB8:             RGB -> BGR")
                    print(f"  OUTPUT SHAPE:     {bgr_frame.shape}")
                    print(f"{'='*60}\n")
                return

        else:
            # Unknown format: log and attempt raw extraction
            res3, rawNp = IKapC.ItkBufferToNumPy(hBuffer)
            if res3 == IKapCDef.ITKSTATUS_OK and rawNp is not None:
                if diag_first:
                    print(f"  UNKNOWN FORMAT:   '{pix_fmt}' — raw shape={rawNp.shape}, size={rawNp.size}")
                    print(f"  WARNING: Cannot determine correct conversion. Passing raw data.")
                    print(f"{'='*60}\n")
                with self.lock:
                    if len(rawNp.shape) == 1:
                        try:
                            rawNp = rawNp.reshape((img_h, img_w, 3))
                        except ValueError:
                            try:
                                rawNp = rawNp.reshape((img_h, img_w))
                                rawNp = cv2.cvtColor(rawNp, cv2.COLOR_GRAY2BGR)
                            except ValueError:
                                pass
                    self.latest_frame = rawNp.copy()

    def get_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def disconnect(self):
        if not sdk_available:
            return
            
        # Stop stream if running
        if self.m_hStream and self.m_hStream.value != 0:
            try:
                IKapC.ItkStreamStop(self.m_hStream)
                IKapC.ItkStreamUnregisterCallback(self.m_hStream, IKapCDef.ITKSTREAM_VAL_EVENT_TYPE_END_OF_FRAME)
                IKapC.ItkDevFreeStream(self.m_hStream)
            except Exception as e:
                print(f"Error freeing stream: {e}")
            self.m_hStream = ctypes.c_void_p(None)
            
        # Close device
        if self.m_hDev and self.m_hDev.value != 0:
            try:
                IKapC.ItkDevClose(self.m_hDev)
            except Exception as e:
                print(f"Error closing device: {e}")
            self.m_hDev = ctypes.c_void_p(None)

        # Free conversion buffer
        if self.m_hBufferConvert and self.m_hBufferConvert.value:
            try:
                IKapC.ItkBufferFree(self.m_hBufferConvert)
            except Exception as e:
                print(f"Error freeing conversion buffer: {e}")
            self.m_hBufferConvert = ctypes.c_void_p(None)
            
        # Reset connection state
        self.is_connected = False
        self.latest_frame = None
        self.actual_pixel_format = ""
        
    def update_features(self, exposure=None, gain=None, gamma=None, pixel_format=None, trigger_mode=None):
        if not self.is_connected or not self.m_hDev or self.m_hDev.value == 0:
            return False, "Camera is not connected."
            
        with self.lock:
            # --- Apply Camera Features ---
            if exposure is not None:
                try:
                    IKapC.ItkDevSetDouble(self.m_hDev, b"ExposureTime", float(exposure))
                    print(f"Updated ExposureTime: {exposure}")
                except Exception as e:
                    print(f"Failed to set ExposureTime: {e}")

            if gain is not None:
                try:
                    IKapC.ItkDevSetDouble(self.m_hDev, b"Gain", float(gain))
                    print(f"Updated Gain: {gain}")
                except Exception as e:
                    print(f"Failed to set Gain: {e}")

            if gamma is not None:
                try:
                    IKapC.ItkDevSetDouble(self.m_hDev, b"Gamma", float(gamma))
                    print(f"Updated Gamma: {gamma}")
                except Exception as e:
                    print(f"Failed to set Gamma: {e}")

            if pixel_format:
                try:
                    IKapC.ItkDevFromString(self.m_hDev, b"PixelFormat", pixel_format.encode('utf-8'))
                    print(f"Updated PixelFormat: {pixel_format}")
                except Exception as e:
                    print(f"Failed to set PixelFormat: {e}")

            if trigger_mode:
                try:
                    IKapC.ItkDevFromString(self.m_hDev, b"TriggerMode", trigger_mode.encode('utf-8'))
                    print(f"Updated TriggerMode: {trigger_mode}")
                except Exception as e:
                    print(f"Failed to set TriggerMode: {e}")
            return True, "Features updated successfully."

cam = CameraStreamer()
atexit.register(cam.disconnect)

def video_processing_loop():
    global video_cap, is_processing, stream_source, latest_raw_frame, latest_annotated_frame, current_detections
    consecutive_failures = 0
    _vloop_counter = 0
    print("[VideoLoop] Thread started!")

    while True:
        try:
            _vloop_counter += 1
            if _vloop_counter <= 3 or _vloop_counter % 100 == 0:
                print(f"[VideoLoop] tick #{_vloop_counter}, is_processing={is_processing}, stream_source={stream_source!r}", flush=True)

            if stream_source == "gige":
                if not cam.is_connected:
                    time.sleep(0.05)
                    continue
                frame = cam.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue
                ret = True
            else:
                if not is_processing or video_cap is None or not video_cap.isOpened():
                    time.sleep(0.05)
                    continue

                ret, frame = video_cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    print("[Video Feed] Too many consecutive frame read failures. Pausing feed.")
                    with lock:
                        is_processing = False
                    continue

                # Loop video if source is a file
                if isinstance(stream_source, str) and not stream_source.startswith("rtsp"):
                    print("[Video Feed] Loop reached: Re-opening video file.")
                    with lock:
                        video_cap.release()
                        video_cap = cv2.VideoCapture(stream_source)
                    consecutive_failures = 0
                    time.sleep(0.03)
                    continue
                else:
                    time.sleep(0.05)
                    continue

            consecutive_failures = 0

            # Save raw frame for YOLO thread
            with lock:
                latest_raw_frame = frame.copy()

            # Resize frame to standard 640px width for sharp text and crisp annotations
            h_ann, w_ann = frame.shape[:2]
            UI_WIDTH = 640  # 640px provides crisp readable text with fast encoding
            if w_ann > UI_WIDTH:
                scale_ann = UI_WIDTH / w_ann
                annotated_frame = cv2.resize(frame, (UI_WIDTH, int(h_ann * scale_ann)))
            else:
                scale_ann = 1.0
                annotated_frame = frame.copy()

            with lock:
                dets = list(current_detections)

            # First pass: collect and draw all masks on a single overlay
            overlay = None
            for det in dets:
                class_name = det["class_name"]
                if class_name in DEFECT_CLASSES:
                    mask_pts = det.get("mask")
                    if mask_pts is not None:
                        color = (0, 255, 255) if class_name == "line_mark" else (0, 0, 255)
                        pts = np.array(mask_pts, np.int32)
                        pts[:, 0] = (pts[:, 0] * scale_ann).astype(int)
                        pts[:, 1] = (pts[:, 1] * scale_ann).astype(int)
                        pts = pts.reshape((-1, 1, 2))
                        
                        if overlay is None:
                            overlay = annotated_frame.copy()
                            
                        cv2.fillPoly(overlay, [pts], color)

            # Apply all semi-transparent masks at once
            if overlay is not None:
                cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)

            # Second pass: draw bounding boxes, borders, and labels
            for det in dets:
                x1 = int(det["box"][0] * scale_ann)
                y1 = int(det["box"][1] * scale_ann)
                x2 = int(det["box"][2] * scale_ann)
                y2 = int(det["box"][3] * scale_ann)

                class_name = det["class_name"]
                
                color = (0, 255, 0)
                text_color = (0, 0, 0) # default black text
                
                if class_name in ["front", "circle_front", "cricle_front", "polygen_front", "polygon_front"]:
                    color = (0, 165, 255)
                elif class_name in ["back", "circle_back", "cricle_back", "polygen_back", "polygon_back"]:
                    color = (255, 0, 255)
                elif class_name in ["serial", "serial_area"]:
                    color = (255, 255, 0)
                elif class_name == "catch_plug":
                    color = (255, 200, 0)
                elif class_name in ["lwd", "lwb", "su2i", "wide"]:
                    color = (0, 115, 255)
                    text_color = (255, 255, 255)
                elif class_name in DEFECT_CLASSES:
                    color = (0, 0, 255) # Red box
                    text_color = (255, 255, 255) # White text for defects

                if class_name in DEFECT_CLASSES and det.get("mask") is not None:
                    pts = np.array(det["mask"], np.int32)
                    pts[:, 0] = (pts[:, 0] * scale_ann).astype(int)
                    pts[:, 1] = (pts[:, 1] * scale_ann).astype(int)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.polylines(annotated_frame, [pts], True, color, 2)
                else:
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

                # Draw label without confidence percentage (normalize typos like cricle -> circle)
                label = format_detection_label(class_name)
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
                text_x = x1
                text_y = max(y1 - 5, text_h + 5)
                cv2.rectangle(annotated_frame, (text_x, text_y - text_h - 4), (text_x + text_w + 4, text_y + 2), color, -1)
                cv2.putText(annotated_frame, label, (text_x + 2, text_y - 1), cv2.FONT_HERSHEY_DUPLEX, 0.45, text_color, 1, cv2.LINE_AA)

            # --- Draw MOCK Box if present ---
            if MOCK_BBOX_PCT is not None:
                mbx1 = int(MOCK_BBOX_PCT[0] * w_ann)
                mby1 = int(MOCK_BBOX_PCT[1] * h_ann)
                mbx2 = int(MOCK_BBOX_PCT[2] * w_ann)
                mby2 = int(MOCK_BBOX_PCT[3] * h_ann)
                cv2.rectangle(annotated_frame, (mbx1, mby1), (mbx2, mby2), (255, 0, 255), max(2, int(3 * scale_ann)))
                (tw, th), _ = cv2.getTextSize("MOCK", cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale_ann, max(1, int(2 * scale_ann)))
                cv2.rectangle(annotated_frame, (mbx1, mby1 - th - 5), (mbx1 + tw, mby1), (255, 0, 255), -1)
                cv2.putText(annotated_frame, "MOCK", (mbx1, mby1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale_ann, (255, 255, 255), max(1, int(2 * scale_ann)))

            # --- Draw Distance Gauge Overlay on Live UI Feed (Rectangle, Polygon & Circle Back) ---
            with lock:
                raw_part = (
                    current_cycle.get("locked_part_type")
                    or active_cycle_data.get("locked_model_key")
                    or current_cycle.get("part_type")
                    or ""
                )
                curr_model = str(raw_part).upper()
                if curr_model == "AUTO" and current_distance_overlay and current_distance_overlay.get("is_valid"):
                    dm_name = str(current_distance_overlay.get("model_name", "")).upper()
                    if dm_name.startswith("CIRCLE"):
                        curr_model = "CIRCLE"
                    elif dm_name == "AI3":
                        curr_model = "POLYGON"
                    elif dm_name in ("SU21", "LWB"):
                        curr_model = "RECTANGLE"
                dist_overlay = current_distance_overlay if curr_model in ("RECTANGLE", "POLYGEN", "POLYGON", "CIRCLE") else None
            if dist_overlay and (dist_overlay.get("is_valid") or dist_overlay.get("plug_ref_fail")) and SU21_GAUGE is not None:
                SU21_GAUGE.draw_overlay(annotated_frame, dist_overlay, scale=scale_ann)

            # --- Draw ROI on Live UI Feed ---
            roi_cfg = APP_CONFIG.get("roi")
            rx, ry, rw, rh = roi_cfg if roi_cfg else (0, 0, 0, 0)
            
            # Scale ROI to UI resolution
            if w_ann > UI_WIDTH:
                rx = int(rx * scale_ann)
                ry = int(ry * scale_ann)
                rw = int(rw * scale_ann)
                rh = int(rh * scale_ann)
                
            ui_h, ui_w = annotated_frame.shape[:2]
            margin = int(10 * scale_ann) if scale_ann < 1.0 else 10
            if rw <= 0 or rh <= 0:
                rx, ry, rw, rh = margin, margin, ui_w - (2 * margin), ui_h - (2 * margin)
                
            roi_warning = current_cycle.get("roi_warning", False)
            
            import time as _time
            if roi_warning:
                flash_on = int(_time.time() * 2) % 2 == 0
                roi_color    = (0, 0, 180) if flash_on else (30, 0, 80)
                inner_color  = (0, 0, 255) if flash_on else (0, 0, 120)
                overlay_alpha = 0.35 if flash_on else 0.0
            else:
                roi_color    = (0, 255, 0)
                inner_color  = (255, 255, 255)
                overlay_alpha = 0.0

            if roi_warning and overlay_alpha > 0:
                flash_overlay = annotated_frame.copy()
                cv2.rectangle(flash_overlay, (rx, ry), (rx + rw, ry + rh), (0, 0, 80), -1)
                cv2.addWeighted(flash_overlay, overlay_alpha, annotated_frame, 1 - overlay_alpha, 0, annotated_frame)

            cv2.rectangle(annotated_frame, (rx, ry), (rx + rw, ry + rh), roi_color, max(2, int(5 * scale_ann)))
            cv2.rectangle(annotated_frame, (rx + 2, ry + 2), (rx + rw - 2, ry + rh - 2), inner_color, 1)
            
            roi_label = "!! OUT OF BOUNDS !!" if roi_warning else "ROI"
            font_scale = max(0.5, 0.85 * scale_ann) if roi_warning else max(0.4, 0.7 * scale_ann)
            (lw, lh), _ = cv2.getTextSize(roi_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            cv2.rectangle(annotated_frame, (rx, ry - lh - 6), (rx + lw + 6, ry), (0, 0, 0), -1)
            cv2.putText(annotated_frame, roi_label, (rx + 3, ry - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale, roi_color, 2)
            # ---------------------------------

            # Encode annotated frame to JPEG with high quality (80) for sharp text
            ret2, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ret2:
                with lock:
                    latest_annotated_frame = buffer.tobytes()

            # Speed throttle - read at true video FPS
            if isinstance(stream_source, str) and not stream_source.startswith("rtsp"):
                fps = video_cap.get(cv2.CAP_PROP_FPS) if video_cap else 30
                if fps <= 0:
                    fps = 30
                time.sleep(1.0 / fps)
            else:
                time.sleep(0.001)

        except Exception as e:
            import traceback
            print(f"[VideoLoop] EXCEPTION: {e}")
            traceback.print_exc()
            time.sleep(0.5)


# -------------------------------
# Dedicated Background YOLO Worker Thread
# -------------------------------
def yolo_worker_loop():
    global YOLO_MODEL, latest_raw_frame, current_detections, active_cycle_data, current_cycle, current_distance_overlay, SU21_GAUGE
    init_models()
    
    _debug_counter = 0
    while True:
        if not is_processing or latest_raw_frame is None:
            time.sleep(0.01)
            continue
            
        # Grab copy of latest raw frame
        with lock:
            frame_to_process = latest_raw_frame.copy()
            state = active_cycle_data.get("state", "WAITING_FRONT")
        
        _debug_counter += 1
        if _debug_counter % 30 == 0:
            print(f"[YOLO] Running inference frame #{_debug_counter}, state={state}")
            
        h_orig, w_orig = frame_to_process.shape[:2]
        
        # Resize frame for YOLO inference: Fit with black edges in 1024x1024
        target_imgsz = int(APP_CONFIG.get("ai", {}).get("imgsz", YOLO_IMGSZ))
        scale = min(target_imgsz / w_orig, target_imgsz / h_orig)
        new_w = int(round(w_orig * scale))
        new_h = int(round(h_orig * scale))
        pad_x = (target_imgsz - new_w) // 2
        pad_y = (target_imgsz - new_h) // 2
        
        frame_resized = np.zeros((target_imgsz, target_imgsz, 3), dtype=np.uint8)
        frame_scaled = cv2.resize(frame_to_process, (new_w, new_h))
        frame_resized[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = frame_scaled
            
        try:
            # Multi-model selection: respect manual UI selection first, then locked cycle key, then auto-detection
            detected_shape = None
            cached_geom = None
            with lock:
                locked_key = active_cycle_data.get("locked_model_key")
                manual_key = ACTIVE_MODEL_KEY

            if manual_key and manual_key != "AUTO" and manual_key in PART_MODELS and PART_MODELS[manual_key]["model"] is not None:
                active_model_key = manual_key
                with lock:
                    active_cycle_data["locked_model_key"] = manual_key
                    current_cycle["locked_part_type"] = manual_key
                    current_cycle["part_type"] = manual_key
            elif locked_key and locked_key in PART_MODELS and PART_MODELS[locked_key]["model"] is not None and state != "WAITING_FRONT":
                active_model_key = locked_key
            else:
                # In WAITING_FRONT or when searching: dynamically adjust to whatever part they are showing!
                cached_geom = get_fueldoor_geometry(frame_to_process, use_orb=True)
                detected_shape = cached_geom[0]
                if detected_shape in PART_MODELS and PART_MODELS[detected_shape]["model"] is not None:
                    active_model_key = detected_shape
                    with lock:
                        votes = active_cycle_data.setdefault("shape_votes", {})
                        votes[detected_shape] = votes.get(detected_shape, 0) + 1
                        current_cycle["part_type"] = detected_shape
                elif locked_key and locked_key in PART_MODELS:
                    active_model_key = locked_key
                else:
                    active_model_key = "RECTANGLE" if detected_shape == "RECTANGLE" else ("CIRCLE" if detected_shape == "CIRCLE" else "POLYGEN")

            active_yolo = PART_MODELS[active_model_key]["model"] or YOLO_MODEL

            # Determine minimum threshold for YOLO to return all relevant boxes
            min_thresh = min(CLASS_CONF_THRESHOLDS.values()) if CLASS_CONF_THRESHOLDS else YOLO_CONF_THRESHOLD
            run_thresh = min(float(min_thresh), float(YOLO_CONF_THRESHOLD))
            
            # Run inference matching native training resolution (1024x1024)
            results = active_yolo(frame_resized, verbose=False, conf=run_thresh, imgsz=target_imgsz)

            new_detections = []
            frame_holes = 0
            frame_defects = []
            
            # Frame with annotations for saving
            annotated_frame = frame_to_process.copy()
            

            has_front_detected = False
            has_back_detected = False
            front_box = None
            back_box = None
            front_class = None  # Will be 'front', 'circle_front', or 'polygen_front'
            back_class = None   # Will be 'back', 'circle_back', 'cricle_back', or 'polygen_back'
            detected_back_panel_class = None  # Strictly set only when YOLO detects the model's panel back class
            front_conf = -1.0
            back_conf = -1.0
            plug_box = None
            plug_class = None
            plug_conf = -1.0
            rect_variant_frame = None
            rect_variant_conf = -1.0
            
            # Track sub-feature detections for fallback (circular shapes that don't detect front/back)
            sub_feature_boxes = []  # Collect all non-front/back bounding boxes
            has_serial_detected = False
            has_holes_detected = False
            has_defect_detected = False
            
            # --- ROI SETUP & DRAWING ---
            roi_cfg = APP_CONFIG.get("roi")
            rx, ry, rw, rh = roi_cfg if roi_cfg else (0, 0, 0, 0)
            ui_scale = w_orig / 480.0 if w_orig > 480 else 1.0
            rx = int(rx * ui_scale)
            ry = int(ry * ui_scale)
            rw = int(rw * ui_scale)
            rh = int(rh * ui_scale)
            
            margin = 10
            if rw <= 0 or rh <= 0:
                rx, ry, rw, rh = margin, margin, w_orig - (2 * margin), h_orig - (2 * margin)
                
            roi_warning = False
            any_lid_outside_roi = False
            
            if results:
                boxes = results[0].boxes
                names = results[0].names
                
                # Rule: if any panel class box TOUCHES or goes OUTSIDE the ROI
                # Only activate ROI trigger if Waiting for Fuel Lid (step1_status) is OK, and we aren't in the middle of removing it
                if current_cycle.get("step1_status") == "OK" and state != "WAITING_REMOVE":
                    PANEL_CLASSES = [
                        "front", "circle_front", "cricle_front", "polygen_front", "polygon_front",
                        "back", "circle_back", "cricle_back", "polygen_back", "polygon_back"
                    ]
                    roi_conf_threshold = APP_CONFIG.get("ai", {}).get("roi_confidence_threshold", 0.55)
                    for box in boxes:
                        cls_id = int(box.cls[0].cpu().item())
                        class_name = names[cls_id].lower()
                        conf = float(box.conf[0].cpu().item())
                        if conf < roi_conf_threshold:
                            continue
                        if class_name in PANEL_CLASSES:
                            xyxy_resized = box.xyxy[0].cpu().numpy()
                            bx1 = int((xyxy_resized[0] - pad_x) / scale)
                            by1 = int((xyxy_resized[1] - pad_y) / scale)
                            bx2 = int((xyxy_resized[2] - pad_x) / scale)
                            by2 = int((xyxy_resized[3] - pad_y) / scale)
                            bx1, by1 = max(0, bx1), max(0, by1)
                            bx2, by2 = min(w_orig, bx2), min(h_orig, by2)
                            
                            if bx2 <= bx1 or by2 <= by1:
                                continue

                            # Verify part presence first - do NOT trigger ROI alarm on empty tray hallucinations
                            presence_cfg = APP_CONFIG.get("ai", {}).get("part_presence", {})
                            blue_t = presence_cfg.get("blue_thresh", 0.75)
                            metal_t = presence_cfg.get("metal_min_ratio", 0.15)
                            lap_t = presence_cfg.get("laplacian_variance_min", 150.0)
                            roi_patch = frame_to_process[by1:by2, bx1:bx2]
                            if not has_part(roi_patch, blue_t, metal_t, lap_t):
                                continue

                            # ROI BOUNDARY DETECTION (WITH ADJUSTABLE SIDE/VERTICAL TOLERANCE)
                            # The green box is at rx, ry.
                            # We mathematically expand the invisible alarm trigger line outwards 
                            # using ROI_SIDE_TOLERANCE_PCT.
                            side_tol = int(w_orig * ROI_SIDE_TOLERANCE_PCT / 100)
                            vert_tol = int(h_orig * ROI_SIDE_TOLERANCE_PCT / 100)
                            
                            if (bx1 < rx - side_tol or
                                bx2 > rx + rw + side_tol or
                                by1 < ry - vert_tol or
                                by2 > ry + rh + vert_tol):
                                roi_warning = True
                                any_lid_outside_roi = True
                                break

                # OVERRIDE WITH MOCK BOX IF IT EXISTS
                if MOCK_BBOX_PCT is not None:
                    roi_warning = False
                    any_lid_outside_roi = False
                    
                    mbx1 = int(MOCK_BBOX_PCT[0] * w_orig)
                    mby1 = int(MOCK_BBOX_PCT[1] * h_orig)
                    mbx2 = int(MOCK_BBOX_PCT[2] * w_orig)
                    mby2 = int(MOCK_BBOX_PCT[3] * h_orig)
                    
                    side_tol = int(w_orig * ROI_SIDE_TOLERANCE_PCT / 100)
                    vert_tol = int(h_orig * ROI_SIDE_TOLERANCE_PCT / 100)
                    if (mbx1 < rx - side_tol or
                        mbx2 > rx + rw + side_tol or
                        mby1 < ry - vert_tol or
                        mby2 > ry + rh + vert_tol):
                        roi_warning = True
                        any_lid_outside_roi = True

                with lock:
                    current_cycle["roi_warning"] = roi_warning

                if any_lid_outside_roi:
                    frame_defects.append("out_of_bounds")
                    has_defect_detected = True

            # Draw the ROI boundary on the live feed ALWAYS. Green if safe, Flashy dark red if out of bounds.
            import time as _time
            if roi_warning:
                # Flash between dark red and bright red at ~2Hz
                flash_on = int(_time.time() * 2) % 2 == 0
                roi_color    = (0, 0, 180) if flash_on else (30, 0, 80)   # bright red <-> dark red (BGR)
                inner_color  = (0, 0, 255) if flash_on else (0, 0, 120)
                overlay_alpha = 0.35 if flash_on else 0.0
            else:
                roi_color    = (0, 255, 0)   # solid green
                inner_color  = (255, 255, 255)
                overlay_alpha = 0.0

            # Dark red filled overlay flash on the whole frame when warning
            if roi_warning and overlay_alpha > 0:
                flash_overlay = annotated_frame.copy()
                cv2.rectangle(flash_overlay, (rx, ry), (rx + rw, ry + rh), (0, 0, 80), -1)
                cv2.addWeighted(flash_overlay, overlay_alpha, annotated_frame, 1 - overlay_alpha, 0, annotated_frame)

            # Outer thick border
            cv2.rectangle(annotated_frame, (rx, ry), (rx + rw, ry + rh), roi_color, 5)
            # Inner contrasting border
            cv2.rectangle(annotated_frame, (rx + 5, ry + 5), (rx + rw - 5, ry + rh - 5), inner_color, 1)
            # Corner accent marks (L-shaped corners for extra visibility)
            corner_len = max(30, min(rw, rh) // 8)
            corner_thickness = 6
            corners = [(rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)]
            dirs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
            for (cx, cy), (dx, dy) in zip(corners, dirs):
                cv2.line(annotated_frame, (cx, cy), (cx + dx * corner_len, cy), roi_color, corner_thickness)
                cv2.line(annotated_frame, (cx, cy), (cx, cy + dy * corner_len), roi_color, corner_thickness)
            # ROI label
            roi_label  = "!! OUT OF BOUNDS !!" if roi_warning else "ROI"
            label_color = roi_color
            font_scale  = 0.85 if roi_warning else 0.7
            font_thick  = 2
            (lw, lh), _ = cv2.getTextSize(roi_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            cv2.rectangle(annotated_frame, (rx, ry - lh - 10), (rx + lw + 10, ry), (0, 0, 0), -1)
            cv2.putText(annotated_frame, roi_label, (rx + 5, ry - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_color, font_thick)
            
            if results:
                FULL_PLATE_CLASSES = [
                    "front", "circle_front", "cricle_front", "polygen_front", "polygon_front",
                    "back", "circle_back", "cricle_back", "polygen_back", "polygon_back"
                ]
                panel_box_area = None
                frame_has_front = False
                frame_has_back = False

                for box in boxes:
                    cls_id = int(box.cls[0].cpu().item())
                    class_name = names[cls_id].lower()
                    conf = float(box.conf[0].cpu().item())

                    if conf < CLASS_CONF_THRESHOLDS.get(class_name, YOLO_CONF_THRESHOLD):
                        continue

                    if class_name in ["front", "circle_front", "cricle_front", "polygen_front", "polygon_front"]:
                        frame_has_front = True
                        xyxy_r = box.xyxy[0].cpu().numpy()
                        bw = (xyxy_r[2] - xyxy_r[0]) / scale
                        bh = (xyxy_r[3] - xyxy_r[1]) / scale
                        panel_box_area = max(panel_box_area or 0, bw * bh)
                    elif class_name in ["back", "circle_back", "cricle_back", "polygen_back", "polygon_back"]:
                        frame_has_back = True
                        xyxy_r = box.xyxy[0].cpu().numpy()
                        bw = (xyxy_r[2] - xyxy_r[0]) / scale
                        bh = (xyxy_r[3] - xyxy_r[1]) / scale
                        panel_box_area = max(panel_box_area or 0, bw * bh)
                    elif class_name in ["serial", "serial_area"]:
                        frame_has_back = True
                
                # Determine plate area from YOLO panel box or physical geometry
                geom_shape, geom_bbox, geom_area = cached_geom if cached_geom is not None else get_fueldoor_geometry(frame_to_process, use_orb=False)
                geom_box_area = (geom_bbox[2] * geom_bbox[3]) if geom_bbox else None
                reference_plate_area = panel_box_area or geom_box_area

                max_defect_plate_ratio = APP_CONFIG.get("ai", {}).get("max_defect_plate_ratio", 0.50)
                frame_area = w_orig * h_orig

                for box_idx, box in enumerate(boxes):
                    xyxy_resized = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0].cpu().item())
                    class_name = names[cls_id].lower()
                    
                    # We process all classes
                    conf = float(box.conf[0].cpu().item())
                    
                    if conf < CLASS_CONF_THRESHOLDS.get(class_name, YOLO_CONF_THRESHOLD):
                        continue
                        
                    mask_polygon = None
                    if getattr(results[0], 'masks', None) is not None and len(results[0].masks.xy) > box_idx:
                        segment = results[0].masks.xy[box_idx]
                        if segment is not None and len(segment) > 0:
                            segment_scaled = segment.copy()
                            segment_scaled[:, 0] = np.clip((segment_scaled[:, 0] - pad_x) / scale, 0, w_orig)
                            segment_scaled[:, 1] = np.clip((segment_scaled[:, 1] - pad_y) / scale, 0, h_orig)
                            mask_polygon = segment_scaled.astype(int).tolist()
                    
                    # Map coordinates back to original frame size
                    x1 = int((xyxy_resized[0] - pad_x) / scale)
                    y1 = int((xyxy_resized[1] - pad_y) / scale)
                    x2 = int((xyxy_resized[2] - pad_x) / scale)
                    y2 = int((xyxy_resized[3] - pad_y) / scale)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w_orig, x2), min(h_orig, y2)
                    
                    box_w = x2 - x1
                    box_h = y2 - y1
                    box_area = box_w * box_h

                    # --- Full-Plate Annotation Guard ---
                    # ONLY legitimate panel classes (Front / Back) are allowed to cover the full part.
                    # If any defect or other class is falsely predicted as covering the full plate,
                    # HIDE it and DO NOT count it as a defect.
                    if class_name not in FULL_PLATE_CLASSES:
                        is_full_plate_hallucination = False
                        if reference_plate_area and box_area > (reference_plate_area * max_defect_plate_ratio):
                            is_full_plate_hallucination = True
                        elif box_area > (frame_area * 0.25) or (box_w > w_orig * 0.55 and box_h > h_orig * 0.55):
                            is_full_plate_hallucination = True
                            
                        if is_full_plate_hallucination:
                            logger.info(f"Filtered out false full-plate annotation for '{class_name}' (area={box_area}, ratio={box_area/(reference_plate_area or frame_area):.2f})")
                            continue  # Skip: do NOT draw, do NOT count in defects
                    # -----------------------------------
                    
                    # --- Empty Tray Filter ---
                    # Apply empty tray filtering to all classes
                    presence_cfg = APP_CONFIG.get("ai", {}).get("part_presence", {})
                    blue_t = presence_cfg.get("blue_thresh", 0.75)
                    metal_t = presence_cfg.get("metal_min_ratio", 0.15)
                    lap_t = presence_cfg.get("laplacian_variance_min", 150.0)
                    
                    if class_name not in DEFECT_CLASSES:
                        roi = frame_to_process[y1:y2, x1:x2]
                        if not has_part(roi, blue_t, metal_t, lap_t):
                            logger.info(f"Filtered out empty tray misclassified as '{class_name}' (conf: {conf:.2f})")
                            continue # Skip this bounding box
                    else:
                        # Fast and accurate filter: remove tiny false positive defects based on area
                        min_defect_area = APP_CONFIG.get("ai", {}).get("min_defect_area", 200)
                        if box_area < min_defect_area:
                            logger.info(f"Filtered out {class_name} due to small area ({box_area} < {min_defect_area})")
                            continue
                    # ------------------------------------
                    

                    new_detections.append({
                        "box": [x1, y1, x2, y2],
                        "class_name": class_name, "mask": mask_polygon,
                        "conf": conf
                    })
                    
                    # Draw annotations for saved images
                    color = (0, 255, 0)
                    text_color = (0, 0, 0) # default black text
                    if class_name in ["front", "circle_front", "cricle_front", "polygen_front", "polygon_front"]: color = (0, 165, 255)
                    elif class_name in ["back", "circle_back", "cricle_back", "polygen_back", "polygon_back"]: color = (255, 0, 255)
                    elif class_name in ["serial", "serial_area"]: color = (255, 255, 0)
                    elif class_name == "catch_plug": color = (255, 200, 0)
                    elif class_name in ["lwd", "lwb", "su2i", "wide"]:
                        color = (0, 115, 255)
                        text_color = (255, 255, 255)
                    elif class_name in DEFECT_CLASSES: 
                        color = (0, 0, 255) # Red box
                        text_color = (255, 255, 255) # White text for defects
                    
                    if class_name in DEFECT_CLASSES:
                        if mask_polygon is not None:
                            pts = np.array(mask_polygon, np.int32).reshape((-1, 1, 2))
                            overlay = annotated_frame.copy()
                            cv2.fillPoly(overlay, [pts], color)
                            cv2.addWeighted(overlay, 0.3, annotated_frame, 0.7, 0, annotated_frame)
                            cv2.polylines(annotated_frame, [pts], True, color, 3)
                        else:
                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                    else:
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                        
                    label = format_detection_label(class_name)
                    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    text_x = x1
                    text_y = max(y1 - 10, text_h + 10)
                    cv2.rectangle(annotated_frame, (text_x, text_y - text_h - 4), (text_x + text_w, text_y + 2), color, -1)
                    cv2.putText(annotated_frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
                    
                    # Track sub-features for fallback
                    if class_name in SUB_FEATURE_CLASSES:
                        sub_feature_boxes.append((x1, y1, x2, y2))
                        if class_name in ["serial", "serial_area"]:
                            has_serial_detected = True
                        elif class_name == "holes":
                            if frame_has_back or (not frame_has_front and not frame_has_back):
                                has_holes_detected = True
                    
                    if class_name in DEFECT_CLASSES:
                        if class_name in ["hole_missing", "hole_spec_error"] and not frame_has_back:
                            pass
                        elif class_name in BACK_ONLY_DEFECT_CLASSES and (frame_has_front and not frame_has_back):
                            # Hinge legs, catch plug, and flange cuts only exist on the rear bracket
                            pass
                        elif class_name in ["bulge", "dent"] and (frame_has_front and not frame_has_back) and box_area < 800:
                            # Filter tiny spot-weld and rivet impressions on the front flap (< 800 px)
                            logger.info(f"Filtered out normal front spot-weld/texture misclassified as '{class_name}' (area={box_area})")
                            pass
                        else:
                            frame_defects.append(class_name)

                    if class_name == "holes":
                        # Count holes when back is detected OR in fallback mode (no panel detected)
                        if frame_has_back or (not frame_has_front and not frame_has_back):
                            frame_holes += 1
                    elif class_name in ["front", "circle_front", "cricle_front", "polygen_front", "polygon_front"]:
                        has_front_detected = True
                        if conf > front_conf:
                            front_box = (x1, y1, x2, y2)
                            front_class = class_name  # Track whether it's 'front', 'circle_front', etc.
                            front_conf = conf
                    elif class_name in ["back", "circle_back", "cricle_back", "polygen_back", "polygon_back"]:
                        has_back_detected = True
                        if conf > back_conf:
                            back_box = (x1, y1, x2, y2)
                            back_class = class_name  # Track the actual detected back class
                            detected_back_panel_class = class_name
                            back_conf = conf
                    elif class_name in ["serial", "serial_area"]:
                        has_back_detected = True
                    elif class_name in ["catch_plug", "catchplug_bend", "catchplug_wide"]:
                        if conf > plug_conf:
                            plug_box = (x1, y1, x2, y2)
                            plug_class = class_name
                            plug_conf = conf
                    elif class_name in ["su2i", "lwd", "lwb"]:
                        if conf > rect_variant_conf:
                            rect_variant_frame = "LWB" if class_name in ("lwd", "lwb") else "SU21"
                            rect_variant_conf = conf
                        
                    # Feature: Treat serial or holes as back panel if back panel box is missing
                    if class_name in ["serial", "serial_area", "holes"] and back_class is None:
                        curr_ft = active_cycle_data.get("front_type")
                        if curr_ft == "circle":
                            back_class = "circle_back"
                        elif curr_ft == "polygen":
                            back_class = "polygen_back"
                        else:
                            back_class = "back"
                        # Do not set back_box to avoid false mismatch triggers on circle vs standard,
                        # but we still mark back_class to indicate the back was conceptually captured.

            # --- Distance Measurement Gauge (RECTANGLE: SU21/LWB, POLYGEN: AI3, CIRCLE: CIRCLE) ---
            # Activate strictly when YOLO detects the active model's dependent back panel class
            detected_circle = (front_class in ("circle_front", "cricle_front")) or (
                detected_back_panel_class in PART_MODELS["CIRCLE"]["back_classes"]
            )
            detected_poly = (front_class in ("polygen_front", "polygon_front")) or (
                detected_back_panel_class in PART_MODELS["POLYGEN"]["back_classes"]
            )
            detected_rect = (front_class in PART_MODELS["RECTANGLE"]["front_classes"]) or (
                detected_back_panel_class in PART_MODELS["RECTANGLE"]["back_classes"]
            )
            is_circle_model = detected_circle or (
                (active_model_key == "CIRCLE")
                or (active_cycle_data.get("locked_model_key") == "CIRCLE")
                or (active_cycle_data.get("front_type") == "circle")
            )
            is_polygen_model = (not is_circle_model) and (
                detected_poly
                or (active_model_key == "POLYGEN")
                or (active_cycle_data.get("locked_model_key") == "POLYGEN")
                or (active_cycle_data.get("front_type") == "polygen")
            )
            is_rectangle_model = (not is_circle_model) and (not is_polygen_model) and (
                detected_rect
                or (active_model_key == "RECTANGLE")
                or (active_cycle_data.get("locked_model_key") == "RECTANGLE")
                or (active_cycle_data.get("front_type") == "standard")
            )
            is_gauge_model = is_rectangle_model or is_polygen_model or is_circle_model

            front_only_visible = (front_box is not None) and (not has_back_detected) and (detected_back_panel_class is None)
            # Lazy back-model ORB auto-correct: ONLY run when YOLO found NO back panel/serial/holes for locked_key
            if (
                (not manual_key or manual_key == "AUTO")
                and locked_key
                and state == "WAITING_BACK"
                and active_cycle_data.get("back_path") is None
                and not has_back_detected
                and detected_back_panel_class is None
                and not has_serial_detected
                and not has_holes_detected
                and not front_only_visible
            ):
                orb_back = _match_back_part_orb(frame_to_process)
                with lock:
                    if orb_back is not None and orb_back != locked_key and orb_back in PART_MODELS and PART_MODELS[orb_back]["model"] is not None:
                        if active_cycle_data.get("orb_override_key") == orb_back:
                            active_cycle_data["orb_override_count"] = active_cycle_data.get("orb_override_count", 0) + 1
                        else:
                            active_cycle_data["orb_override_key"] = orb_back
                            active_cycle_data["orb_override_count"] = 1
                        if active_cycle_data["orb_override_count"] >= 2:
                            logger.info(f"[Model Auto-Correct] Corrected model from {locked_key} to {orb_back} via back-panel ORB match")
                            active_model_key = orb_back
                            active_cycle_data["locked_model_key"] = orb_back
                            active_cycle_data["front_type"] = "circle" if orb_back == "CIRCLE" else ("polygen" if orb_back == "POLYGEN" else "standard")
                            active_cycle_data["distance_measurement"] = None
                            active_cycle_data["report_distance_measurement"] = None
                            active_cycle_data["report_distance_frame"] = None
                            active_cycle_data["rect_variant"] = None
                            active_cycle_data["circle_variant"] = None
                            active_cycle_data["rect_no_variant_frames"] = 0
                            active_cycle_data["back_confirmed_frames"] = 0
                            active_cycle_data["orb_override_key"] = None
                            active_cycle_data["orb_override_count"] = 0
                            current_cycle["locked_part_type"] = "POLYGON" if orb_back == "POLYGEN" else orb_back
                            current_cycle["part_type"] = "POLYGON" if orb_back == "POLYGEN" else orb_back
                            current_cycle["gauge_distance"] = None
                    else:
                        active_cycle_data["orb_override_key"] = None
                        active_cycle_data["orb_override_count"] = 0
            elif has_back_detected or detected_back_panel_class is not None:
                with lock:
                    active_cycle_data["orb_override_key"] = None
                    active_cycle_data["orb_override_count"] = 0

            orb_switching = active_cycle_data.get("orb_override_count", 0) > 0
            back_already_confirmed = (
                state == "WAITING_BACK"
                and active_cycle_data.get("back_path") is not None
                and (has_back_detected or has_serial_detected or has_holes_detected)
                and not front_only_visible
            )
            if is_polygen_model:
                variant_hint = "AI3"
                should_run_gauge = (
                    (detected_back_panel_class in PART_MODELS["POLYGEN"]["back_classes"])
                    or back_already_confirmed
                ) and not orb_switching
            elif is_circle_model:
                variant_hint = "CIRCLE_1"
                should_run_gauge = (
                    (detected_back_panel_class in PART_MODELS["CIRCLE"]["back_classes"])
                    or back_already_confirmed
                ) and not orb_switching
            elif is_rectangle_model:
                if rect_variant_frame is not None:
                    active_cycle_data["rect_variant"] = rect_variant_frame
                    active_cycle_data["rect_no_variant_frames"] = 0
                rect_detected_back = (detected_back_panel_class in PART_MODELS["RECTANGLE"]["back_classes"]) or back_already_confirmed
                rect_variant_hint = rect_variant_frame or active_cycle_data.get("rect_variant")
                if rect_detected_back:
                    if rect_variant_hint is not None:
                        variant_hint = rect_variant_hint
                        should_run_gauge = not orb_switching
                    else:
                        # Wait 3 back-detected frames for YOLO 'su2i'/'lwd' detection before ORB fallback
                        active_cycle_data["rect_no_variant_frames"] = active_cycle_data.get("rect_no_variant_frames", 0) + 1
                        variant_hint = None
                        should_run_gauge = (active_cycle_data.get("rect_no_variant_frames", 0) >= 3) and not orb_switching
                else:
                    active_cycle_data["rect_no_variant_frames"] = 0
                    variant_hint = None
                    should_run_gauge = False
            else:
                variant_hint = None
                should_run_gauge = False

            distance_measurement_res = None
            if is_gauge_model and should_run_gauge and SU21_GAUGE is not None:
                try:
                    distance_measurement_res = SU21_GAUGE.measure(
                        frame_to_process,
                        plug_box=plug_box,
                        plug_class=plug_class,
                        variant_hint=variant_hint,
                        back_box=back_box,
                    )
                except Exception as g_err:
                    logger.error(f"[Distance Gauge] Error during measurement: {g_err}")

            # Fallback variant mark annotation on live/saved frames when YOLO skips su2i/lwd under glare/shadow
            if is_rectangle_model and distance_measurement_res and distance_measurement_res.get("is_valid"):
                has_variant_mark = any(d["class_name"] in ("su2i", "lwd", "lwb") for d in new_detections)
                vbox = distance_measurement_res.get("variant_box")
                dm_name = distance_measurement_res.get("model_name")
                if not has_variant_mark and vbox and dm_name in ("SU21", "LWB"):
                    v_cls = "lwb" if dm_name == "LWB" else "su2i"
                    vx1, vy1, vx2, vy2 = [int(v) for v in vbox]
                    new_detections.append({
                        "box": [vx1, vy1, vx2, vy2],
                        "class_name": v_cls,
                        "mask": None,
                        "conf": 0.90,
                    })
                    v_color = (0, 115, 255)
                    v_label = format_detection_label(v_cls)
                    (tw, th), _ = cv2.getTextSize(v_label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    tx = vx1
                    ty = max(vy1 - 10, th + 10)
                    cv2.rectangle(annotated_frame, (vx1, vy1), (vx2, vy2), v_color, 3)
                    cv2.rectangle(annotated_frame, (tx, ty - th - 4), (tx + tw, ty + 2), v_color, -1)
                    cv2.putText(annotated_frame, v_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            with lock:
                if not is_gauge_model:
                    # Clear distance overlay, gauge data, and distance defects if active part is not a gauge model
                    current_distance_overlay = None
                    current_cycle["gauge_distance"] = None
                    active_cycle_data["distance_measurement"] = None
                    active_cycle_data["dist_ng_streak"] = 0
                    active_cycle_data["dist_history"] = []
                    active_cycle_data["stable_dist_mm"] = None
                    active_cycle_data["dist_last_model"] = None
                    active_cycle_data["dist_last_center"] = None
                    active_cycle_data["dist_hold_frames"] = 0
                    active_cycle_data["report_distance_measurement"] = None
                    active_cycle_data["report_distance_frame"] = None
                    _reset_plug_fail_state(active_cycle_data, clear_defects=True)
                    active_cycle_data["defects_detected"].discard("distance_out_of_spec")
                    active_cycle_data["defects_detected"].discard("distance_ng")
                    if any(d in ("distance_out_of_spec", "distance_ng", "catch_plug_misaligned", "catch_plug_bend") for d in frame_defects):
                        frame_defects = [d for d in frame_defects if d not in ("distance_out_of_spec", "distance_ng", "catch_plug_misaligned", "catch_plug_bend")]
                else:
                    # Detect physical part movement (> 25 px shift) so old overlay/history never stick at old position
                    cur_part_center = None
                    if back_box is not None:
                        cur_part_center = ((back_box[0] + back_box[2]) * 0.5, (back_box[1] + back_box[3]) * 0.5)
                    elif plug_box is not None:
                        cur_part_center = ((plug_box[0] + plug_box[2]) * 0.5, (plug_box[1] + plug_box[3]) * 0.5)

                    prev_part_center = active_cycle_data.get("dist_last_center")
                    if cur_part_center is not None and prev_part_center is not None:
                        shift_px = float(np.hypot(cur_part_center[0] - prev_part_center[0], cur_part_center[1] - prev_part_center[1]))
                        if shift_px > 25.0:
                            active_cycle_data["dist_history"] = []
                            active_cycle_data["stable_dist_mm"] = None
                            active_cycle_data["dist_ng_streak"] = 0
                            active_cycle_data["dist_hold_frames"] = 0
                            active_cycle_data["distance_measurement"] = None
                            _reset_plug_fail_state(active_cycle_data, clear_defects=False)
                            current_distance_overlay = None
                            current_cycle["gauge_distance"] = None
                            active_cycle_data["dist_last_center"] = cur_part_center

                    if distance_measurement_res and distance_measurement_res.get("is_valid") and distance_measurement_res.get("mm") is not None:
                        if is_circle_model and distance_measurement_res.get("model_name") == "CIRCLE_1":
                            active_cycle_data["circle_variant"] = "CIRCLE_1"
                        _reset_plug_fail_state(active_cycle_data, clear_defects=True)
                        active_cycle_data["dist_hold_frames"] = 0
                        if cur_part_center is not None:
                            active_cycle_data["dist_last_center"] = cur_part_center
                        elif distance_measurement_res.get("pt_a") and distance_measurement_res.get("pt_b"):
                            pa_r, pb_r = distance_measurement_res["pt_a"], distance_measurement_res["pt_b"]
                            active_cycle_data["dist_last_center"] = ((pa_r[0] + pb_r[0]) * 0.5, (pa_r[1] + pb_r[1]) * 0.5)

                        # --- Temporal Stabilization Filter (Rolling Median + Deadband Hysteresis) ---
                        gauge_cfg = APP_CONFIG.get("ai", {}).get("gauge", {}) if isinstance(APP_CONFIG.get("ai"), dict) else {}
                        hist_window = int(gauge_cfg.get("history_window", 7))
                        deadband = float(gauge_cfg.get("deadband_mm", 0.05))
                        ema_alpha = float(gauge_cfg.get("smoothing_factor", 0.35))

                        cur_model = distance_measurement_res.get("model_name")
                        last_model = active_cycle_data.get("dist_last_model")
                        dist_hist = active_cycle_data.setdefault("dist_history", [])
                        if last_model != cur_model:
                            dist_hist.clear()
                            active_cycle_data["stable_dist_mm"] = None
                            active_cycle_data["dist_last_model"] = cur_model

                        raw_mm = float(distance_measurement_res["mm"])
                        dist_hist.append(raw_mm)
                        if len(dist_hist) > hist_window:
                            dist_hist.pop(0)

                        # 1. Median filter over window of recent frames (rejects glare/blur outliers)
                        med_mm = float(np.median(dist_hist))

                        # 2. Deadband / Hysteresis (suppresses micro-pixel jitter from re-triggering UI changes)
                        prev_stable = active_cycle_data.get("stable_dist_mm")
                        if prev_stable is None:
                            stable_mm = med_mm
                        else:
                            delta = abs(med_mm - prev_stable)
                            if delta < deadband:
                                stable_mm = prev_stable
                            else:
                                # Smooth EMA transition towards the new median
                                stable_mm = (ema_alpha * med_mm) + ((1.0 - ema_alpha) * prev_stable)
                                if abs(med_mm - stable_mm) < 0.015:
                                    stable_mm = med_mm

                        active_cycle_data["stable_dist_mm"] = stable_mm

                        # 3. Recalculate deviation and status using the stabilized distance
                        nom_mm = float(distance_measurement_res.get("nominal_mm", 140.769))
                        tol_mm = float(distance_measurement_res.get("tolerance_mm", 1.0))
                        final_mm = round(float(stable_mm), 2)
                        final_dev = round(float(final_mm - nom_mm), 2)
                        final_status = "OK" if abs(final_dev) <= (tol_mm + 1e-9) else "NG"

                        distance_measurement_res["raw_mm"] = raw_mm
                        distance_measurement_res["mm"] = final_mm
                        distance_measurement_res["dev"] = final_dev
                        distance_measurement_res["status"] = final_status

                        if distance_measurement_res["status"] == "NG":
                            active_cycle_data["dist_ng_streak"] = active_cycle_data.get("dist_ng_streak", 0) + 1
                            if active_cycle_data["dist_ng_streak"] >= 2:
                                frame_defects.append("distance_out_of_spec")
                                has_defect_detected = True
                                active_cycle_data["defects_detected"].add("distance_out_of_spec")
                                active_cycle_data["distance_measurement"] = distance_measurement_res
                                active_cycle_data["report_distance_measurement"] = dict(distance_measurement_res)
                                active_cycle_data["report_distance_frame"] = frame_to_process.copy()
                                current_distance_overlay = distance_measurement_res
                                current_cycle["gauge_distance"] = distance_measurement_res
                                try:
                                    SU21_GAUGE.draw_overlay(annotated_frame, distance_measurement_res, scale=1.0)
                                    SU21_GAUGE.log_ng(distance_measurement_res, annotated_frame)
                                except Exception as g_log_err:
                                    logger.error(f"[Distance Gauge] Error logging NG: {g_log_err}")
                            else:
                                # Hold prior confirmed/OK overlay while 1st NG frame awaits confirmation
                                if active_cycle_data.get("report_distance_measurement") is None:
                                    active_cycle_data["report_distance_measurement"] = dict(distance_measurement_res)
                                    active_cycle_data["report_distance_frame"] = frame_to_process.copy()
                                current_distance_overlay = active_cycle_data.get("distance_measurement") or distance_measurement_res
                                current_cycle["gauge_distance"] = active_cycle_data.get("distance_measurement")
                        else:
                            active_cycle_data["dist_ng_streak"] = 0
                            active_cycle_data["distance_measurement"] = distance_measurement_res
                            active_cycle_data["report_distance_measurement"] = dict(distance_measurement_res)
                            active_cycle_data["report_distance_frame"] = frame_to_process.copy()
                            current_distance_overlay = distance_measurement_res
                            current_cycle["gauge_distance"] = distance_measurement_res
                            active_cycle_data["defects_detected"].discard("distance_out_of_spec")
                            active_cycle_data["defects_detected"].discard("distance_ng")
                    elif (
                        state == "WAITING_BACK"
                        and (has_back_detected or detected_back_panel_class is not None)
                        and active_cycle_data.get("distance_measurement")
                        and active_cycle_data["distance_measurement"].get("is_valid")
                    ):
                        # Dynamic recovery retention: hold briefly ONLY across up to 3 frames of transient blur
                        hold_cnt = active_cycle_data.get("dist_hold_frames", 0) + 1
                        active_cycle_data["dist_hold_frames"] = hold_cnt
                        if hold_cnt <= 3:
                            current_distance_overlay = active_cycle_data["distance_measurement"]
                            current_cycle["gauge_distance"] = active_cycle_data["distance_measurement"]
                        else:
                            current_distance_overlay = None
                            current_cycle["gauge_distance"] = None
                    else:
                        active_cycle_data["dist_hold_frames"] = 0
                        current_distance_overlay = None
                        current_cycle["gauge_distance"] = None

                    # --- Debounced Catch-Plug Unmeasurable / Misaligned Alarm ---
                    # Trigger when back panel is settled and gauge fails to locate reference point
                    if not (distance_measurement_res and distance_measurement_res.get("is_valid")):
                        gauge_cfg = APP_CONFIG.get("ai", {}).get("gauge", {}) if isinstance(APP_CONFIG.get("ai"), dict) else {}
                        plug_settle_sec = float(gauge_cfg.get("plug_settle_sec", 0.25))
                        plug_fail_min_frames = int(gauge_cfg.get("plug_fail_min_frames", 3))
                        plug_fail_min_sec = float(gauge_cfg.get("plug_fail_min_sec", 0.55))

                        now_ts = time.time()
                        has_any_back = (detected_back_panel_class is not None) or has_back_detected or has_serial_detected or has_holes_detected
                        if state == "WAITING_BACK" and has_any_back and not front_only_visible and active_cycle_data.get("back_first_seen_time") is None:
                            active_cycle_data["back_first_seen_time"] = now_ts

                        back_seen_ts = active_cycle_data.get("back_first_seen_time")
                        gauge_attempted_fail = (distance_measurement_res is not None and not distance_measurement_res.get("is_valid"))
                        # Allow minor 1-frame YOLO back-class blink if back_path/back features remain visible
                        blink_grace = (
                            not should_run_gauge
                            and active_cycle_data.get("plug_fail_streak", 0) > 0
                            and has_any_back
                            and not front_only_visible
                        )
                        is_settled_back = (
                            state == "WAITING_BACK"
                            and not front_only_visible
                            and not orb_switching
                            and not roi_warning
                            and has_any_back
                            and (back_seen_ts is not None)
                            and ((now_ts - back_seen_ts) >= plug_settle_sec)
                            and (gauge_attempted_fail or blink_grace)
                        )

                        prev_fail_center = active_cycle_data.get("plug_fail_last_center")
                        part_moving = False
                        if cur_part_center is not None and prev_fail_center is not None:
                            move_px = float(np.hypot(cur_part_center[0] - prev_fail_center[0], cur_part_center[1] - prev_fail_center[1]))
                            if move_px > 35.0:
                                part_moving = True

                        if is_settled_back and not part_moving:
                            active_cycle_data["plug_fail_last_center"] = cur_part_center or prev_fail_center
                            if gauge_attempted_fail:
                                active_cycle_data["plug_fail_streak"] = active_cycle_data.get("plug_fail_streak", 0) + 1
                            if active_cycle_data.get("plug_fail_start_time") is None:
                                active_cycle_data["plug_fail_start_time"] = now_ts
                            reason = (distance_measurement_res or {}).get("fail_reason") or active_cycle_data.get("plug_fail_reason") or (
                                "catch_plug_bend" if plug_class in ("catchplug_bend", "catchplug_wide") else "catch_plug_misaligned"
                            )
                            active_cycle_data["plug_fail_reason"] = reason

                            elapsed_fail = now_ts - active_cycle_data["plug_fail_start_time"]
                            if active_cycle_data["plug_fail_streak"] >= plug_fail_min_frames and elapsed_fail >= plug_fail_min_sec:
                                other_reason = "catch_plug_misaligned" if reason == "catch_plug_bend" else "catch_plug_bend"
                                active_cycle_data["defects_detected"].discard(other_reason)
                                active_cycle_data["defects_detected"].add(reason)
                                active_cycle_data["distance_measurement"] = None
                                active_cycle_data["report_distance_measurement"] = None
                                active_cycle_data["report_distance_frame"] = None
                                frame_defects.append(reason)
                                has_defect_detected = True

                                fail_gauge_lbl = (
                                    (distance_measurement_res or {}).get("model_name")
                                    or active_cycle_data.get("circle_variant")
                                    or active_cycle_data.get("rect_variant")
                                    or ("AI3" if is_polygen_model else ("CIRCLE_1" if is_circle_model else "SU21"))
                                )
                                current_distance_overlay = {
                                    "model_name": fail_gauge_lbl,
                                    "is_valid": False,
                                    "plug_ref_fail": True,
                                    "fail_reason": reason,
                                    "status": "NG",
                                }
                                if SU21_GAUGE is not None:
                                    SU21_GAUGE.draw_fail_overlay(annotated_frame, fail_gauge_lbl, reason, scale=1.0)
                                    if not active_cycle_data.get("plug_fail_logged"):
                                        active_cycle_data["plug_fail_logged"] = True
                                        try:
                                            SU21_GAUGE.log_ng(current_distance_overlay, annotated_frame)
                                        except Exception as g_log_err:
                                            logger.error(f"[Distance Gauge] Error logging plug_fail NG: {g_log_err}")
                        elif state != "WAITING_BACK" or front_only_visible or not has_any_back or part_moving:
                            active_cycle_data["plug_fail_streak"] = 0
                            active_cycle_data["plug_fail_start_time"] = None
                            active_cycle_data["plug_fail_reason"] = None
                            active_cycle_data["plug_fail_logged"] = False
                            if cur_part_center is not None:
                                active_cycle_data["plug_fail_last_center"] = cur_part_center

            # OCR logic (runs asynchronously)
            # GUARD: Only attempt OCR after front has been captured (temp_folder exists)
            # and we are in WAITING_BACK state. This prevents stale OCR threads from
            # contaminating new cycles.
            ocr_state = active_cycle_data["state"]
            if active_cycle_data["serial_number"] is None and active_cycle_data["temp_folder"] is not None and ocr_state == "WAITING_BACK":
                # Find the best target for OCR according to priority
                ocr_target_det = None
                
                # Only trigger OCR when back panel (or circle_back, polygen_back) is confirmed in the frame
                back_in_frame = any(d["class_name"] in ["back", "circle_back", "cricle_back", "polygen_back", "polygon_back", "serial", "serial_area", "holes"] for d in new_detections)

                # Check for classes in priority order - only proceed if back is visible
                if back_in_frame:
                    for cls_target in ["serial", "serial_area"]:
                        matches = [d for d in new_detections if d["class_name"] == cls_target and d["conf"] >= OCR_CONF_THRESHOLD]
                        if matches:
                            ocr_target_det = max(matches, key=lambda x: x["conf"])
                            break
                        
                if ocr_target_det:
                    with lock:
                        if active_cycle_data["ocr_start_time"] is None:
                            active_cycle_data["ocr_start_time"] = time.time()
                        time_elapsed = time.time() - active_cycle_data["ocr_start_time"]

                    class_name = ocr_target_det["class_name"]
                    is_ocr_target = False

                    if class_name in ["serial", "serial_area"]:
                        # Give the part 0.4 seconds to settle before taking the OCR crop to avoid motion blur on the long-exposure camera
                        if time_elapsed >= 0.4:
                            is_ocr_target = True
                    else:
                        is_ocr_target = False

                    if is_ocr_target:
                        with lock:
                            should_start_ocr = not active_cycle_data["ocr_thread_active"]

                        if should_start_ocr:
                            with lock:
                                active_cycle_data["ocr_thread_active"] = True

                            print(f"\n[OCR TARGET]")
                            print(f"class = {class_name}")
                            print(f"confidence = {ocr_target_det['conf']}")
                            print(f"bounding_box = {ocr_target_det['box']}")
                            print(f"source_type = {class_name}\n")

                            x1, y1, x2, y2 = ocr_target_det["box"]

                            # If we're cropping from serial_area, prefer the tighter 'serial' box inside it
                            if class_name == "serial_area":
                                serial_matches = [d for d in new_detections if d["class_name"] == "serial"]
                                if serial_matches:
                                    best_serial = max(serial_matches, key=lambda x: x["conf"])
                                    x1, y1, x2, y2 = best_serial["box"]
                                    print(f"[OCR] Using tighter 'serial' box inside serial_area: {best_serial['box']}")
                            
                            # Extract the expected serial-number region from this back-side crop
                            # If it's the whole back, we still use the bounding box as the source region
                            padding = 15
                            x1_pad = max(0, x1 - padding)
                            y1_pad = max(0, y1 - padding)
                            x2_pad = min(w_orig, x2 + padding)
                            y2_pad = min(h_orig, y2 + padding)

                            crop = frame_to_process[y1_pad:y2_pad, x1_pad:x2_pad]

                            h_crop, w_crop = crop.shape[:2]
                            if h_crop > 0 and h_crop < 80:
                                scale_factor = 3.0 if h_crop < 40 else 2.0
                                crop = cv2.resize(crop, (0, 0), fx=scale_factor, fy=scale_factor,
                                                  interpolation=cv2.INTER_CUBIC)

                            print(f"[OCR CROP]")
                            print(f"crop shape = {crop.shape}")
                            print(f"crop path = RAM")
                            print(f"source class = {class_name}\n")

                            print(f"[OCR REQUEST]")
                            print(f"sending crop to OCR server\n")

                            next_crop_num = len(active_cycle_data["serial_votes"]) + 1
                            active_cycle_data["latest_back_frame"] = frame_to_process.copy()
                            threading.Thread(
                                target=process_ocr_async,
                                args=(crop, active_cycle_data["temp_folder"], next_crop_num, active_cycle_data),
                                daemon=True
                            ).start()
                        elif class_name in ["circle_back", "cricle_back", "back", "polygen_back", "polygon_back"]:
                            # If we couldn't start OCR (thread busy), it's not a complete failure yet, just skipping this frame
                            pass
                    else:
                        if class_name in ["circle_back", "cricle_back", "back", "polygen_back", "polygon_back"]:
                            print(f"[OCR ERROR] Back-side detection found but OCR crop was not generated")
                else:
                    with lock:
                        t_start = active_cycle_data["ocr_start_time"]
                    if t_start is not None and (time.time() - t_start) > 3.5:
                        print(f"[OCR ERROR] OCR was never triggered")

            with lock:
                current_detections = new_detections
                needs_reset = False

                # Update defect tracker and back-hole max BEFORE state transitions / finalization
                if state in ["WAITING_FRONT", "WAITING_BACK", "WAITING_REMOVE"]:
                    current_cycle["holes_count"] = frame_holes
                    tracker = active_cycle_data.get("defect_tracker", {})
                    detected_classes = set(
                        d for d in frame_defects
                        if d not in ("out_of_bounds", "distance_out_of_spec", "distance_ng", "catch_plug_misaligned", "catch_plug_bend")
                    )

                    locked_front = active_cycle_data.setdefault("locked_front_defects", set())
                    for d in detected_classes:
                        if d not in tracker:
                            tracker[d] = {"hit_count": 1, "miss_count": 0, "status": "PENDING"}
                        else:
                            tracker[d]["hit_count"] += 1
                            tracker[d]["miss_count"] = 0

                        if tracker[d]["hit_count"] >= 3:
                            tracker[d]["status"] = "CONFIRMED"
                            active_cycle_data["defects_detected"].add(d)
                            if state == "WAITING_FRONT" or (has_front_detected and not has_back_detected):
                                locked_front.add(d)

                    to_remove = []
                    for d, info in tracker.items():
                        if d not in detected_classes:
                            info["miss_count"] += 1
                            if info["status"] == "PENDING" and info["miss_count"] >= 15:
                                to_remove.append(d)
                            elif info["status"] == "CONFIRMED" and info["miss_count"] >= 5:
                                # Preserve confirmed front defects after flipping to Back / Remove
                                if d in locked_front and state != "WAITING_FRONT":
                                    continue
                                to_remove.append(d)
                                active_cycle_data["defects_detected"].discard(d)
                                locked_front.discard(d)

                    for d in to_remove:
                        del tracker[d]

                    # Keep confirmed front defects active throughout the cycle
                    if state != "WAITING_FRONT" and locked_front:
                        active_cycle_data["defects_detected"].update(locked_front)

                    active_cycle_data["defect_tracker"] = tracker
                    # Save annotated defect frame only after at least one defect in this frame is confirmed
                    confirmed_in_frame = [d for d in frame_defects if d in active_cycle_data["defects_detected"]]
                    if (
                        confirmed_in_frame
                        and (has_front_detected or has_back_detected)
                        and active_cycle_data["temp_folder"] is not None
                        and active_cycle_data.get("defect_frame_path") is None
                    ):
                        defect_file = os.path.join(active_cycle_data["temp_folder"], "defect_frame.jpg")
                        cv2.imwrite(defect_file, annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        active_cycle_data["defect_frame_path"] = defect_file
                        logger.info(f"[Defect Frame] Saved annotated defect frame: {defect_file} (confirmed: {confirmed_in_frame})")
                    if active_cycle_data["temp_folder"] is not None or (state == "WAITING_BACK" and back_box is not None):
                        active_cycle_data["max_holes_detected"] = min(
                            2, max(active_cycle_data["max_holes_detected"], frame_holes)
                        )

                # Precompute OCR state flags before state machine so all branches and post-updates can safely reference them
                ocr_done = active_cycle_data.get("serial_number") is not None
                _ocr_start = active_cycle_data.get("ocr_start_time")
                _back_seen = active_cycle_data.get("back_first_seen_time")
                ocr_timeout = ((_ocr_start is not None) and (time.time() - _ocr_start > OCR_FALLBACK_TIMEOUT)) or \
                              ((_back_seen is not None) and (time.time() - _back_seen > (OCR_FALLBACK_TIMEOUT + 0.5)))

                # Strict State Machine Logic
                if state == "WAITING_FRONT":
                    current_cycle["status"] = "Waiting for Front Panel"
                    current_cycle["instruction"] = "PLACE FUEL DOOR (FRONT)"
                    current_cycle["instruction_color"] = "blue"
                    
                    if front_box and not has_back_detected:
                        if roi_warning:
                            active_cycle_data["front_frames_count"] = 0
                            active_cycle_data["front_first_seen_time"] = None
                            current_cycle["status"] = "Door Out of Bounds!"
                            current_cycle["instruction"] = "PLACE PROPERLY INSIDE FRAME"
                            current_cycle["instruction_color"] = "orange"
                        else:
                            if active_cycle_data["temp_folder"] is None:
                                today_str = datetime.now().strftime("%Y-%m-%d")
                                timestamp = datetime.now().strftime("%H%M%S")
                                temp_path = os.path.join("fuel_door_data", today_str, f"temp_capture_{timestamp}")
                                os.makedirs(temp_path, exist_ok=True)
                                active_cycle_data["temp_folder"] = temp_path
                            current_cycle["step1_status"] = "OK"

                            # Anti-shake distance check
                            cx = (front_box[0] + front_box[2]) / 2
                            cy = (front_box[1] + front_box[3]) / 2
                            prev_cx, prev_cy = active_cycle_data.get("front_box_center") or (cx, cy)
                            dist = ((cx - prev_cx)**2 + (cy - prev_cy)**2)**0.5

                            if dist > 10:
                                active_cycle_data["front_frames_count"] = 0
                                active_cycle_data["front_first_seen_time"] = None

                            active_cycle_data["front_box_center"] = (cx, cy)
                            active_cycle_data["front_frames_count"] += 1

                            if active_cycle_data.get("front_first_seen_time") is None:
                                active_cycle_data["front_first_seen_time"] = time.time()

                            time_stable = time.time() - active_cycle_data["front_first_seen_time"]

                            active_cycle_data["front_missing_frames"] = 0

                            if front_class in ["circle_front", "cricle_front"]:
                                expected_model = "CIRCLE"
                            elif front_class in ["polygen_front", "polygon_front"]:
                                expected_model = "POLYGEN"
                            else:
                                expected_model = "RECTANGLE"

                            if time_stable >= 0.2 and active_cycle_data["front_frames_count"] >= 3:
                                if ACTIVE_MODEL_KEY == "AUTO" and detected_shape in PART_MODELS and detected_shape != expected_model:
                                    logger.info(f"[State] Deferring front lock: front_class='{front_class}' ({expected_model}) disagrees with detected shape '{detected_shape}'")
                                    active_cycle_data["front_frames_count"] = 0
                                    active_cycle_data["front_first_seen_time"] = None
                                else:
                                    # Save full raw feed image without annotations and without cropping
                                    full_image = frame_to_process.copy()
                                    front_file = os.path.join(active_cycle_data["temp_folder"], "front.jpg")
                                    cv2.imwrite(front_file, full_image, [cv2.IMWRITE_JPEG_QUALITY, 95])

                                    active_cycle_data["front_path"] = front_file
                                    # Record which front panel type was seen and lock model
                                    if expected_model == "CIRCLE":
                                        active_cycle_data["front_type"] = "circle"
                                        active_cycle_data["locked_model_key"] = "CIRCLE"
                                        current_cycle["locked_part_type"] = "CIRCLE"
                                        current_cycle["part_type"] = "CIRCLE"
                                    elif expected_model == "POLYGEN":
                                        active_cycle_data["front_type"] = "polygen"
                                        active_cycle_data["locked_model_key"] = "POLYGEN"
                                        current_cycle["locked_part_type"] = "POLYGON"
                                        current_cycle["part_type"] = "POLYGON"
                                    else:
                                        active_cycle_data["front_type"] = "standard"
                                        active_cycle_data["locked_model_key"] = "RECTANGLE"
                                        current_cycle["locked_part_type"] = "RECTANGLE"
                                        current_cycle["part_type"] = "RECTANGLE"
                                    logger.info(f"[State] Front captured as type='{active_cycle_data['front_type']}' (model='{active_cycle_data['locked_model_key']}')")
                                    current_cycle["step2_status"] = "OK"
                                    active_cycle_data["state"] = "WAITING_BACK"

                    else:
                        active_cycle_data["front_missing_frames"] = active_cycle_data.get("front_missing_frames", 0) + 1
                        if active_cycle_data["front_missing_frames"] > 8:
                            active_cycle_data["front_frames_count"] = 0
                            active_cycle_data["front_first_seen_time"] = None
                            # If part was removed before front capture was completed, reset back to AUTO cleanly
                            if active_cycle_data["front_missing_frames"] > 15:
                                if active_cycle_data.get("temp_folder") and os.path.exists(active_cycle_data["temp_folder"]):
                                    try:
                                        shutil.rmtree(active_cycle_data["temp_folder"])
                                    except Exception:
                                        pass
                                active_cycle_data["temp_folder"] = None
                                active_cycle_data["shape_votes"] = {}
                                active_cycle_data["defects_detected"].clear()
                                active_cycle_data["locked_front_defects"].clear()
                                active_cycle_data["defect_tracker"] = {}
                                if ACTIVE_MODEL_KEY == "AUTO":
                                    active_cycle_data["locked_model_key"] = None
                                    current_cycle["locked_part_type"] = None
                                    current_cycle["part_type"] = "AUTO"
                                else:
                                    active_cycle_data["locked_model_key"] = ACTIVE_MODEL_KEY
                                    current_cycle["locked_part_type"] = ACTIVE_MODEL_KEY
                                    current_cycle["part_type"] = ACTIVE_MODEL_KEY
                                current_cycle["step1_status"] = "Pending"
                elif state == "WAITING_BACK":
                    ocr_done = active_cycle_data.get("serial_number") is not None
                    
                    if active_cycle_data.get("back_path") is not None:
                        current_cycle["step3_status"] = "OK"
                        if ocr_done:
                            if active_cycle_data.get("defects_detected") or current_cycle.get("result") in ["NG", "FAIL"]:
                                current_cycle["instruction"] = "NG - REMOVE THE PLATE"
                                current_cycle["instruction_color"] = "red"
                                current_cycle["status"] = "Inspection Complete (Defect Detected)"
                            else:
                                current_cycle["instruction"] = "OK - REMOVE THE PLATE"
                                current_cycle["instruction_color"] = "green"
                                current_cycle["status"] = "Inspection Complete (PASS)"
                        else:
                            current_cycle["status"] = "Detecting Serial Number..."
                            current_cycle["instruction"] = "DETECTING SERIAL NUMBER..."
                            current_cycle["instruction_color"] = "blue"
                    else:
                        current_cycle["status"] = "Waiting for Back Panel"
                        current_cycle["instruction"] = "FLIP TO BACK SIDE"
                        current_cycle["instruction_color"] = "blue"
                    
                    # DYNAMIC RECOVERY FOR RECTANGLE & POLYGON DISTANCE MEASUREMENT:
                    # Only treat current-frame valid gauge measurement as physical proof of back panel presence.
                    dist_valid = bool(
                        is_gauge_model
                        and not front_only_visible
                        and not orb_switching
                        and distance_measurement_res
                        and distance_measurement_res.get("is_valid")
                    )

                    if dist_valid:
                        has_back_detected = True
                        if is_polygen_model:
                            back_class = "polygen_back"
                        elif is_circle_model:
                            back_class = "circle_back"
                        else:
                            back_class = "back"
                        front_box = None
                        has_front_detected = False

                    is_back_visible = (back_box is not None) or has_back_detected or has_serial_detected or has_holes_detected or dist_valid
                    is_front_misplaced = (front_box is not None) and not has_back_detected and not has_serial_detected and not dist_valid
                    
                    if is_back_visible and not is_front_misplaced:
                        if roi_warning and not ocr_done and not dist_valid:
                            active_cycle_data["back_frames_count"] = 0
                            active_cycle_data["back_first_seen_time"] = None
                            current_cycle["status"] = "Door Out of Bounds!"
                            current_cycle["instruction"] = "PLACE PROPERLY INSIDE FRAME"
                            current_cycle["instruction_color"] = "orange"
                        else:
                            active_cycle_data["latest_back_frame"] = frame_to_process.copy()
                            active_cycle_data["empty_tray_back_count"] = 0
                            
                            # Dynamically adjust to what part they are showing (no strict blocking)
                            if back_class in ["circle_back", "cricle_back"]:
                                active_cycle_data["locked_model_key"] = "CIRCLE"
                                active_cycle_data["front_type"] = "circle"
                                current_cycle["locked_part_type"] = "CIRCLE"
                                current_cycle["part_type"] = "CIRCLE"
                            elif back_class in ["polygen_back", "polygon_back"]:
                                active_cycle_data["locked_model_key"] = "POLYGEN"
                                active_cycle_data["front_type"] = "polygen"
                                current_cycle["locked_part_type"] = "POLYGON"
                                current_cycle["part_type"] = "POLYGON"
                            elif back_class == "back" or dist_valid:
                                active_cycle_data["locked_model_key"] = "RECTANGLE"
                                current_cycle["locked_part_type"] = "RECTANGLE"
                                current_cycle["part_type"] = "RECTANGLE"

                            # Count frames with back panel visible (capture after 2 frames, or immediately on dist_valid)
                            active_cycle_data["back_confirmed_frames"] += 1
                            active_cycle_data["back_frames_count"] += 1
                        
                            if active_cycle_data.get("back_first_seen_time") is None:
                                active_cycle_data["back_first_seen_time"] = time.time()
                            
                            ocr_done = active_cycle_data.get("serial_number") is not None
                            ocr_start = active_cycle_data.get("ocr_start_time")
                            back_seen_time = active_cycle_data.get("back_first_seen_time")
                            # Comprehensive timeout: either OCR timer elapsed or back visible for > 3.5s
                            ocr_timeout = ((ocr_start is not None) and (time.time() - ocr_start > OCR_FALLBACK_TIMEOUT)) or \
                                          ((back_seen_time is not None) and (time.time() - back_seen_time > (OCR_FALLBACK_TIMEOUT + 0.5)))
                            back_confirmed = (active_cycle_data["back_confirmed_frames"] >= 2)
                            
                            # Capture back once we have either:
                            # (a) 2 frames with back visible, OR
                            # (b) OCR serial confirmed/timed-out
                            if back_confirmed or ocr_done or ocr_timeout:
                                if active_cycle_data.get("back_path") is None:
                                    if not active_cycle_data.get("temp_folder"):
                                        today_str = datetime.now().strftime("%Y-%m-%d")
                                        timestamp = datetime.now().strftime("%H%M%S")
                                        temp_path = os.path.join("fuel_door_data", today_str, f"temp_capture_{timestamp}")
                                        os.makedirs(temp_path, exist_ok=True)
                                        active_cycle_data["temp_folder"] = temp_path

                                    # Save clean unannotated back frame; distance overlay is stamped once cleanly at cycle close
                                    full_raw = frame_to_process.copy()
                                    active_cycle_data["clean_back_raw"] = full_raw.copy()
                                    back_file = os.path.join(active_cycle_data["temp_folder"], "back.jpg")
                                    cv2.imwrite(back_file, full_raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
                                    active_cycle_data["back_path"] = back_file
                                    logger.info(f"[State] Back captured (confirmed_frames={active_cycle_data['back_confirmed_frames']}, dist_valid={dist_valid}, ocr_done={ocr_done})")
                                
                                # Step 3 = OK immediately the moment back is confirmed
                                current_cycle["step3_status"] = "OK"
                                
                                if ocr_timeout and not ocr_done:
                                    active_cycle_data["serial_number"] = "serial_missing"
                                    current_cycle["serial"] = "serial_missing"
                                    current_cycle["confidence"] = "0.00%"
                                    current_cycle["instruction"] = "NG - SERIAL MISSING - REMOVE THE PLATE"
                                    current_cycle["instruction_color"] = "red"
                                    current_cycle["status"] = "Inspection Complete (Serial Missing)"
                                elif ocr_done:
                                    dm_ready = bool(
                                        active_cycle_data.get("distance_measurement")
                                        and active_cycle_data["distance_measurement"].get("is_valid")
                                    )
                                    if active_cycle_data.get("defects_detected") or current_cycle.get("result") in ["NG", "FAIL"]:
                                        current_cycle["instruction"] = "NG - REMOVE THE PLATE"
                                        current_cycle["instruction_color"] = "red"
                                        current_cycle["status"] = "Inspection Complete (Defect Detected)"
                                    elif is_gauge_model and not dm_ready:
                                        # Do NOT show green OK before distance gauge either measures or confirms plug NG
                                        current_cycle["status"] = "Verifying Distance Gauge..."
                                        current_cycle["instruction"] = "CHECKING CATCH PLUG / GAUGE..."
                                        current_cycle["instruction_color"] = "blue"
                                    else:
                                        current_cycle["instruction"] = "OK - REMOVE THE PLATE"
                                        current_cycle["instruction_color"] = "green"
                                        current_cycle["status"] = "Inspection Complete (PASS)"
                                else:
                                    # Back saved, but OCR still running — stay in WAITING_BACK
                                    current_cycle["status"] = "Detecting Serial Number..."
                                    current_cycle["instruction"] = "DETECTING SERIAL NUMBER..."
                                    current_cycle["instruction_color"] = "blue"
                    else:
                        # With or without flickering: do not wipe back_confirmed_frames on transient flickers
                        active_cycle_data["back_first_seen_time"] = None
                        back_inspected = (active_cycle_data.get("back_path") is not None) and (ocr_done or ocr_timeout)

                        if back_inspected:
                            # Trigger 2: Fast swap — operator directly placed a new front panel
                            if front_box is not None and has_front_detected and not has_back_detected:
                                logger.info("[State] New FRONT panel detected after back inspection — closing cycle and starting next.")
                                _stamp_final_distance_overlay(active_cycle_data)
                                check_and_finalize_cycle(active_cycle_data)
                                needs_reset = True
                            else:
                                # Trigger 1: Part taken outside (none detected for 3 consecutive frames)
                                active_cycle_data["empty_tray_back_count"] = active_cycle_data.get("empty_tray_back_count", 0) + 1
                                if active_cycle_data["empty_tray_back_count"] >= 3:
                                    logger.info(f"[State] Part taken outside (none detected for 3 frames) — closing cycle for serial {active_cycle_data.get('serial_number')}")
                                    _stamp_final_distance_overlay(active_cycle_data)
                                    check_and_finalize_cycle(active_cycle_data)
                                    needs_reset = True
                        else:
                            # Back was not yet completed
                            if is_front_misplaced:
                                # Operator placed a front panel instead of flipping to back
                                active_cycle_data["back_confirmed_frames"] = 0
                                current_cycle["status"] = "Front Panel Detected!"
                                current_cycle["instruction"] = "PLEASE FLIP DOOR TO BACK SIDE"
                                current_cycle["instruction_color"] = "orange"
                                active_cycle_data["empty_tray_back_count"] = 0
                            else:
                                # Tray is empty while waiting for back
                                active_cycle_data["empty_tray_back_count"] = active_cycle_data.get("empty_tray_back_count", 0) + 1
                                # Only if tray is empty for > 15 frames do we consider it a true absence
                                if active_cycle_data["empty_tray_back_count"] > 15 and active_cycle_data.get("back_path") is None:
                                    active_cycle_data["back_confirmed_frames"] = 0
                                # If tray is empty for > 3 seconds (90 frames), operator abandoned part: reset back to AUTO
                                if active_cycle_data["empty_tray_back_count"] > 90:
                                    logger.info("[Abort] Tray empty in WAITING_BACK for >3s. Aborting abandoned cycle and resetting to AUTO.")
                                    reset_cycle_state()

                        
                elif state == "WAITING_REMOVE":
                    current_cycle["step3_status"] = "OK"
                    if active_cycle_data.get("defects_detected") or current_cycle.get("result") in ["NG", "FAIL"]:
                        current_cycle["instruction"] = "NG - REMOVE THE PLATE"
                        current_cycle["instruction_color"] = "red"
                    else:
                        current_cycle["instruction"] = "OK - REMOVE THE PLATE"
                        current_cycle["instruction_color"] = "green"

                    # Check for ANY detection (panel or sub-features from circular shapes)
                    any_lid_visible = has_front_detected or has_back_detected or len(sub_feature_boxes) > 0
                    if not any_lid_visible:
                        active_cycle_data["remove_frames_count"] += 1
                        # Immediately clear the serial and distance from the UI on the very first frame
                        if active_cycle_data["remove_frames_count"] == 1:
                            current_cycle["serial"] = "------"
                            current_cycle["confidence"] = "- -"
                            current_cycle["status"] = "Plate removed. Saving report..."
                            current_cycle["instruction"] = "REMOVE COMPLETE - SAVING..."
                            current_cycle["instruction_color"] = "orange"
                            current_cycle["gauge_distance"] = None
                            current_distance_overlay = None
                            active_cycle_data["distance_measurement"] = None
                            active_cycle_data["dist_history"] = []
                            active_cycle_data["stable_dist_mm"] = None
                            active_cycle_data["dist_last_model"] = None
                        if active_cycle_data["remove_frames_count"] >= 3:
                            _stamp_final_distance_overlay(active_cycle_data)
                            check_and_finalize_cycle(active_cycle_data)
                            needs_reset = True
                    elif front_box is not None and not has_back_detected and not has_serial_detected:
                        # A NEW front panel appeared — the operator has placed the next part.
                        logger.info("[State] New FRONT detected in WAITING_REMOVE — auto-resetting for next cycle.")
                        _stamp_final_distance_overlay(active_cycle_data)
                        check_and_finalize_cycle(active_cycle_data)
                        needs_reset = True
                    else:
                        # Fallback: if no front and no back panel is detected for 10 frames in WAITING_REMOVE,
                        # plate was removed even if minor sub_feature noise exists on the empty jig
                        if not has_front_detected and not has_back_detected:
                            active_cycle_data["no_panel_remove_count"] = active_cycle_data.get("no_panel_remove_count", 0) + 1
                            if active_cycle_data["no_panel_remove_count"] >= 10:
                                logger.info("[State] No panel detected in WAITING_REMOVE for 10 frames — auto-resetting.")
                                _stamp_final_distance_overlay(active_cycle_data)
                                check_and_finalize_cycle(active_cycle_data)
                                needs_reset = True
                        else:
                            active_cycle_data["no_panel_remove_count"] = 0
                        active_cycle_data["remove_frames_count"] = 0
                        
                # Update UI data outside state transitions
                cur_state = active_cycle_data["state"]
                if cur_state in ["WAITING_FRONT", "WAITING_BACK", "WAITING_REMOVE"]:
                    current_defects = list(active_cycle_data["defects_detected"])
                    if "out_of_bounds" in frame_defects:
                        current_defects.append("out_of_bounds")
                    current_cycle["defects"] = current_defects
                    
                    # Defect result assignment: finalize result in WAITING_REMOVE, when back checks complete, or on any active defect/NG
                    is_back_done = (ocr_done or ocr_timeout) and (active_cycle_data.get("back_path") is not None)
                    has_live_ng = bool(active_cycle_data["defects_detected"])
                    if active_cycle_data["defects_detected"] and (cur_state == "WAITING_REMOVE" or is_back_done or has_live_ng):
                        current_cycle["instruction_color"] = "red"
                        current_cycle["result"] = "NG"
                    elif is_back_done and not active_cycle_data["defects_detected"]:
                        current_cycle["instruction_color"] = "green"
                        current_cycle["result"] = "PASS"
                    elif cur_state != "WAITING_REMOVE" and not current_cycle["status"].startswith("Finished Cycle"):
                        if current_cycle["result"] in ["NG", "PASS"] and not is_back_done and not has_live_ng:
                            current_cycle["result"] = "Awaiting analysis..."
            if needs_reset:
                reset_cycle_state()
                
        except Exception as e:
            import traceback
            logger.error(f"[YOLO Thread Inference Error] {e}")
            logger.error(traceback.format_exc())
            if 'frame_to_process' in locals() and frame_to_process is not None:
                logger.error(f"frame_to_process shape: {frame_to_process.shape}")
            
        time.sleep(0.01)

# -------------------------------
# Disk Space Management (Auto Cleanup)
# -------------------------------
def auto_cleanup_loop():
    """Runs continuously in the background, deleting old files once per day."""
    while True:
        try:
            now = time.time()
            data_dir = "fuel_door_data"
            if os.path.exists(data_dir):
                for folder in os.listdir(data_dir):
                    folder_path = os.path.join(data_dir, folder)
                    # We look for date-formatted folders like "2026-08-22"
                    if os.path.isdir(folder_path) and re.match(r"\d{4}-\d{2}-\d{2}", folder):
                        folder_mtime = os.path.getmtime(folder_path)
                        age_days = (now - folder_mtime) / (24 * 3600)
                        if age_days > RETENTION_DAYS:
                            shutil.rmtree(folder_path, ignore_errors=True)
                            print(f"[Cleanup] Deleted old data folder: {folder}")
        except Exception as e:
            print(f"[Cleanup Error] {e}")
        
        # Sleep for 24 hours
        time.sleep(24 * 3600)

# -------------------------------
# Core Frame Generator Loop (Clients stream here)
# -------------------------------
def gen_frames():
    global latest_annotated_frame, is_processing
    last_yielded_frame = None
    
    while True:
        if not is_processing or latest_annotated_frame is None:
            time.sleep(0.03)
            continue
            
        frame_bytes = latest_annotated_frame
        if frame_bytes != last_yielded_frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            last_yielded_frame = frame_bytes
        else:
            time.sleep(0.01)

# -------------------------------
# API Endpoints
# -------------------------------
@app.route('/')
def index():
    return render_template('index.html', roi_tolerance=ROI_SIDE_TOLERANCE_PCT)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/connect_camera', methods=['POST'])
def connect_camera():
    global video_cap, is_processing, stream_source
    data = request.json
    ip = data.get('ip')
    port = data.get('port')
    user = data.get('user')
    pwd = data.get('pwd')
    path = data.get('path')
    
    rtsp_url = f"rtsp://{user}:{pwd}@{ip}:{port}{path}"
    print(f"[Camera Endpoint] Connecting to RTSP Camera: rtsp://{user}:***@{ip}:{port}{path}")
    
    with lock:
        is_processing = False
        if video_cap:
            video_cap.release()
            print("[Camera Endpoint] Released previous video stream.")
            
        stream_source = rtsp_url
        video_cap = cv2.VideoCapture(stream_source)
        is_processing = True
        reset_cycle_state()
        print(f"[Camera Endpoint] Loaded RTSP stream. is_processing set to True.")
        
    return jsonify({"status": "success", "message": "Camera stream connected"})


@app.route('/upload_video', methods=['POST'])
def upload_video():
    global video_cap, is_processing, stream_source
    if 'video' not in request.files:
        print("[Upload Endpoint] Error: No video file in request.")
        return jsonify({"status": "error", "message": "No video file provided"}), 400
        
    file = request.files['video']
    print(f"[Upload Endpoint] File received: {file.filename}")
    temp_video_path = os.path.join("fuel_door_data", "temp_uploaded_video.mp4")
    os.makedirs("fuel_door_data", exist_ok=True)
    file.save(temp_video_path)
    print(f"[Upload Endpoint] File successfully saved to {temp_video_path}")
    
    with lock:
        is_processing = False
        if video_cap:
            video_cap.release()
            print("[Upload Endpoint] Released previous video stream.")
            
        stream_source = temp_video_path
        video_cap = cv2.VideoCapture(stream_source)
        is_processing = True
        reset_cycle_state()
        print(f"[Upload Endpoint] Loaded stream_source: '{stream_source}'. is_processing set to True.")
        
    return jsonify({"status": "success", "message": "Video uploaded and stream started"})

@app.route('/scan_cameras', methods=['GET'])
def scan_cameras():
    global cam
    return jsonify({'cameras': cam.scan_cameras()})

@app.route('/connect_gige', methods=['POST'])
def connect_gige():
    global cam
    if cam.is_connected:
        return jsonify({"status": "success", "message": "GigE Camera already connected."})
        
    data = request.json or {}
    exposure = data.get('exposure')
    gain = data.get('gain')
    gamma = data.get('gamma')
    pixel_format = data.get('pixel_format')
    trigger_mode = data.get('trigger_mode')
    
    if cam.connect(0, exposure=exposure, gain=gain, gamma=gamma, pixel_format=pixel_format, trigger_mode=trigger_mode):
        global stream_source, is_processing, video_cap
        if video_cap:
            video_cap.release()
            video_cap = None
        stream_source = "gige"
        is_processing = True
        reset_cycle_state()
        return jsonify({"status": "success", "message": "GigE Camera connected successfully!"})
    else:
        return jsonify({"status": "error", "message": cam.last_error_msg})

@app.route('/disconnect_gige', methods=['POST'])
def disconnect_gige():
    global cam, is_processing, stream_source
    try:
        cam.disconnect()
        is_processing = False
        stream_source = 0
        return jsonify({"status": "success", "message": "Camera disconnected successfully."})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to disconnect: {str(e)}"})

@app.route('/update_gige_features', methods=['POST'])
def update_gige_features():
    global cam
    data = request.json or {}
    exposure = data.get('exposure')
    gain = data.get('gain')
    gamma = data.get('gamma')
    pixel_format = data.get('pixel_format')
    trigger_mode = data.get('trigger_mode')
    
    success, msg = cam.update_features(exposure, gain, gamma, pixel_format, trigger_mode)
    if success:
        return jsonify({"status": "success", "message": msg})
    else:
        return jsonify({"status": "error", "message": msg})

@app.route('/camera_status', methods=['GET'])
def camera_status():
    global cam
    return jsonify({
        "connected": cam.is_connected,
        "status": "Connected" if cam.is_connected else "Disconnected",
        "fps": 30,
        "resolution": "High-Res",
        "model": "IKap GigE Camera" if cam.is_connected else ""
    })

@app.route('/camera_diag', methods=['GET'])
def camera_diag():
    """Diagnostic endpoint to report actual camera pixel format and frame info."""
    global cam
    diag = {
        "connected": cam.is_connected,
        "actual_pixel_format": cam.actual_pixel_format,
        "cam_width": cam.cam_width,
        "cam_height": cam.cam_height,
    }
    frame = cam.get_frame()
    if frame is not None:
        diag["frame_shape"] = list(frame.shape)
        diag["frame_dtype"] = str(frame.dtype)
        diag["frame_channels"] = frame.shape[2] if len(frame.shape) == 3 else 1
    else:
        diag["frame_shape"] = None
        diag["frame_dtype"] = None
        diag["frame_channels"] = None
    return jsonify(diag)


@app.route('/status')
def status():
    global is_processing
    resp = dict(current_cycle)
    resp["is_processing"] = is_processing
    resp["capture_state"] = active_cycle_data.get("state", "WAITING_FRONT")
    resp["roi"] = APP_CONFIG.get("roi")
    resp["roi_warning"] = current_cycle.get("roi_warning", False)
    resp["roi_side_tolerance_pct"] = ROI_SIDE_TOLERANCE_PCT
    resp["active_model_mode"] = ACTIVE_MODEL_KEY
    resp["locked_part_type"] = current_cycle.get("locked_part_type")
    dm = current_cycle.get("gauge_distance") or {}
    resp["circle_variant"] = active_cycle_data.get("circle_variant")
    resp["active_gauge_name"] = (
        dm.get("model_name")
        or active_cycle_data.get("circle_variant")
        or active_cycle_data.get("rect_variant")
    )
    return jsonify(resp)

@app.route('/api/set_model', methods=['POST'])
def set_model():
    global ACTIVE_MODEL_KEY, current_distance_overlay
    data = request.get_json() or {}
    mode = data.get("model", "AUTO").upper()
    if mode in ["AUTO", "CIRCLE", "POLYGEN", "RECTANGLE"]:
        ACTIVE_MODEL_KEY = mode
        with lock:
            current_distance_overlay = None
            current_cycle["gauge_distance"] = None
            active_cycle_data["distance_measurement"] = None
            active_cycle_data["dist_ng_streak"] = 0
            active_cycle_data["dist_history"] = []
            active_cycle_data["stable_dist_mm"] = None
            active_cycle_data["dist_last_model"] = None
            active_cycle_data["dist_last_center"] = None
            active_cycle_data["dist_hold_frames"] = 0
            active_cycle_data["report_distance_measurement"] = None
            active_cycle_data["report_distance_frame"] = None
            active_cycle_data["clean_back_raw"] = None
            _reset_plug_fail_state(active_cycle_data, clear_defects=True)
            active_cycle_data["rect_variant"] = None
            active_cycle_data["circle_variant"] = None
            active_cycle_data["rect_no_variant_frames"] = 0
            active_cycle_data["orb_override_key"] = None
            active_cycle_data["orb_override_count"] = 0
            if mode == "AUTO":
                active_cycle_data["locked_model_key"] = None
                active_cycle_data["front_type"] = None
                active_cycle_data["shape_votes"] = {}
                current_cycle["locked_part_type"] = None
                current_cycle["part_type"] = "AUTO"
            else:
                active_cycle_data["locked_model_key"] = mode
                active_cycle_data["front_type"] = "circle" if mode == "CIRCLE" else ("polygen" if mode == "POLYGEN" else "standard")
                current_cycle["locked_part_type"] = mode
                current_cycle["part_type"] = mode
        logger.info(f"[Model Switch] ACTIVE_MODEL_KEY set to {mode}")
        return jsonify({"success": True, "active_model_mode": ACTIVE_MODEL_KEY, "locked_part_type": current_cycle.get("locked_part_type")})
    return jsonify({"success": False, "error": "Invalid model mode"}), 400

@app.route('/api/roi_tolerance', methods=['GET', 'POST'])
def roi_tolerance():
    global ROI_SIDE_TOLERANCE_PCT
    if request.method == 'POST':
        data = request.get_json()
        pct = float(data.get("pct", 0))
        pct = max(0, min(50, pct))  # Clamp between 0% and 50%
        ROI_SIDE_TOLERANCE_PCT = pct
        
        # Save to config.yaml
        if "ai" not in APP_CONFIG:
            APP_CONFIG["ai"] = {}
        APP_CONFIG["ai"]["roi_side_tolerance_pct"] = pct
        try:
            with open(CONFIG_PATH, "w") as f:
                yaml.dump(APP_CONFIG, f)
            logger.info(f"Saved ROI_SIDE_TOLERANCE_PCT={pct} to config.yaml")
        except Exception as e:
            logger.error(f"Failed to save ROI tolerance to config: {e}")
            
        return jsonify({"success": True, "pct": ROI_SIDE_TOLERANCE_PCT})
    return jsonify({"pct": ROI_SIDE_TOLERANCE_PCT})

@app.route('/api/mock_bbox', methods=['POST'])
def mock_bbox_api():
    global MOCK_BBOX_PCT
    data = request.get_json()
    if data and "bbox" in data:
        MOCK_BBOX_PCT = data["bbox"]
    else:
        MOCK_BBOX_PCT = None
    return jsonify({"success": True})

if __name__ == '__main__':
    # Initialize workspace folders
    os.makedirs("fuel_door_data", exist_ok=True)
    init_models()
    
    import subprocess
    import atexit
    
    logger.info("[System] Automatically starting PaddleOCR Server...")
    try:
        ocr_log = open("logs/ocr_server.log", "w", buffering=1)
        # Try specific Python 3.11 launcher first (this runs the server with global GPU python)
        try:
            py311_path = subprocess.check_output(["py", "-3.11", "-c", "import sys; print(sys.executable)"]).decode().strip()
            ocr_process = subprocess.Popen([py311_path, "paddleocr_server.py"], stdout=ocr_log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        except Exception:
            ocr_process = subprocess.Popen([sys.executable, "paddleocr_server.py"], stdout=ocr_log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
            
        def cleanup_ocr():
            logger.info("[System] Shutting down PaddleOCR Server...")
            try:
                ocr_process.terminate()
                ocr_process.wait(timeout=2)
                ocr_log.close()
            except Exception:
                try:
                    ocr_process.kill()
                except:
                    pass
                
        atexit.register(cleanup_ocr)
    except Exception as e:
        logger.error(f"[System] Failed to start PaddleOCR server: {e}")
    
    # Start the video processing background thread
    processing_thread = threading.Thread(target=video_processing_loop, daemon=True)
    processing_thread.start()
    
    # Start the YOLO inference worker thread
    yolo_thread = threading.Thread(target=yolo_worker_loop, daemon=True)
    yolo_thread.start()
    
    # Start the auto-cleanup thread
    cleanup_thread = threading.Thread(target=auto_cleanup_loop, daemon=True)
    cleanup_thread.start()
    
    app.run(host=APP_CONFIG.get("web", {}).get("host", "0.0.0.0"), 
            port=APP_CONFIG.get("web", {}).get("port", 5000), 
            debug=False, threaded=True)

