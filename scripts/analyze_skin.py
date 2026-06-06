import cv2
import numpy as np
import json
import unicodedata
from pathlib import Path
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE    = Path(__file__).parent
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

_LANDMARKER_MODEL = BASE / "face_landmarker.task"

_FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,
              397,365,379,378,400,377,152,148,176,149,150,136,
              172,58,132,93,234,127,162,21,54,103,67,109]

_LM = {
    "top":        10,
    "chin":       152,
    "brow_l":     66,
    "brow_r":     296,
    "eye_top_l":  159,
    "eye_top_r":  386,
    "nose_tip":   4,
    "mouth_top":  0,
    "face_l":     234,
    "face_r":     454,
    "alar_l":     129,
    "alar_r":     358,
}

REGION_COLORS = {
    "forehead":    (200, 230, 255),
    "nose":        (200, 255, 230),
    "left_cheek":  (255, 200, 230),
    "right_cheek": (230, 200, 255),
    "chin":        (255, 230, 200),
    "other":       (180, 180, 180),
}

ACNE_COLOR = (255, 60, 0)
PORE_COLOR = (0, 200, 100)


# ── T존/나비존 폴리곤 ──────────────────────────────────────────────

def _oval_side(pts, y0, y1, side):
    all_p = [(int(pts[i][0]), int(pts[i][1])) for i in _FACE_OVAL]
    mid_x = (min(p[0] for p in all_p) + max(p[0] for p in all_p)) // 2
    sel   = [p for p in all_p
             if (p[0] <= mid_x if side == 'left' else p[0] >= mid_x)
             and y0 <= p[1] <= y1]
    return sorted(sel, key=lambda p: p[1])


def _bezier(p0, ctrl, p1, n=6):
    result = []
    for t in np.linspace(0, 1, n):
        x = int((1-t)**2*p0[0] + 2*(1-t)*t*ctrl[0] + t**2*p1[0])
        y = int((1-t)**2*p0[1] + 2*(1-t)*t*ctrl[1] + t**2*p1[1])
        result.append([x, y])
    return result


def build_pore_zones(pts):
    """T존(이마+코) + 나비존(양 볼) 폴리곤 반환"""
    def px(i): return int(pts[i][0])
    def py(i): return int(pts[i][1])

    fh        = py(152) - py(10)
    extend_up = int(fh * 0.03)
    brow_up   = int(fh * 0.04)   # ↑ 올림: 눈썹 위로 충분히 띄움 (기존 0.015)
    eye_m     = int(fh * 0.055)  # ↓ 내림: 속눈썹 아래로 경계 내림 (기존 0.02)
    y_top     = py(10) - extend_up

    rb = [(px(i), py(i) - brow_up) for i in [70, 63, 105, 66, 107, 55]]
    lb = [(px(i), py(i) - brow_up) for i in [285, 336, 296, 334, 293, 300]]

    y_brow_top = min(min(p[1] for p in rb), min(p[1] for p in lb))
    l_oval_fh  = _oval_side(pts, y_top, y_brow_top, 'left')
    r_oval_fh  = _oval_side(pts, y_top, y_brow_top, 'right')

    bridge_w   = max((px(285) - px(55)) // 3, 30)
    brow_mid_x = (px(55) + px(285)) // 2
    y_bridge   = py(168)
    inner_l    = rb[-1]
    inner_r    = lb[0]
    nose_top_l = (brow_mid_x - bridge_w, y_bridge)
    nose_top_r = (brow_mid_x + bridge_w, y_bridge)
    mid_y      = (inner_l[1] + y_bridge) // 2
    conn_l     = _bezier(inner_l, (inner_l[0], mid_y), nose_top_l, n=6)
    conn_r     = _bezier(nose_top_r, (inner_r[0], mid_y), inner_r, n=6)

    t_zone = np.array(
        l_oval_fh + rb + conn_l
        + [[px(129), py(129)], [px(49), py(4)+18],
           [px(4), py(4)+18], [px(279), py(4)+18], [px(358), py(358)]]
        + conn_r + lb + list(reversed(r_oval_fh)),
        dtype=np.int32
    )

    leye = [(px(i), py(i) + eye_m) for i in [133, 153, 145, 144, 163, 130]]
    reye = [(px(i), py(i) + eye_m) for i in [359, 390, 374, 380, 381, 362]]

    y_jaw   = int(py(0) + (py(152) - py(0)) * 0.45)
    nose_cx = (px(129) + px(358)) // 2

    # 코날개 간격의 20% 만큼 바깥쪽으로 밀어서 인중/콧수염 영역 제외
    ala_off     = int((px(358) - px(129)) * 0.20)
    l_ala_x     = px(129) - ala_off   # 왼쪽 코날개에서 볼 방향으로
    r_ala_x     = px(358) + ala_off   # 오른쪽 코날개에서 볼 방향으로

    ctrl_l      = (l_ala_x, (py(133) + py(129)) // 2)
    beak_l      = _bezier((px(133), py(133)+eye_m), ctrl_l, (l_ala_x, py(129)), n=8)
    ctrl_r      = (r_ala_x, (py(362) + py(358)) // 2)
    beak_r      = _bezier((r_ala_x, py(358)), ctrl_r, (px(362), py(362)+eye_m), n=8)
    l_oval_bt   = _oval_side(pts, leye[-1][1], y_jaw, 'left')
    r_oval_bt   = _oval_side(pts, reye[0][1],  y_jaw, 'right')
    l_bot_inner = _bezier((l_ala_x, py(129)), (l_ala_x, y_jaw), (l_oval_bt[-1][0], y_jaw), n=5)
    r_bot_inner = _bezier((r_oval_bt[-1][0], y_jaw), (r_ala_x, y_jaw), (r_ala_x, py(358)), n=5)

    butterfly_l = np.array(
        beak_l + l_bot_inner + list(reversed(l_oval_bt)) + list(reversed(leye)),
        dtype=np.int32
    )
    butterfly_r = np.array(
        reye + r_oval_bt + r_bot_inner + beak_r,
        dtype=np.int32
    )
    return t_zone, butterfly_l, butterfly_r


def detect_porphyrin(img, pts):
    """T존+나비존 내 포르피린 형광 점 탐지 (UV light, 로컬 밝기 기반)"""
    h, w = img.shape[:2]

    t_zone, b_l, b_r = build_pore_zones(pts)
    t_mask    = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(t_mask, [t_zone], 255)
    b_mask    = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(b_mask, [b_l], 255)
    cv2.fillPoly(b_mask, [b_r], 255)
    zone_mask = cv2.bitwise_or(t_mask, b_mask)

    # zone 바운딩박스 crop → color checker 등 외부 영역 차단
    ys, xs = np.where(zone_mask > 0)
    cx1, cy1 = int(xs.min()), int(ys.min())
    cx2, cy2 = int(xs.max()), int(ys.max())
    gray_crop = cv2.cvtColor(img[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
    zone_crop = zone_mask[cy1:cy2, cx1:cx2]
    t_crop    = t_mask[cy1:cy2, cx1:cx2]

    # 로컬 밝기 기준으로 주변보다 밝은 점 추출 (형광점 = 파란 배경 위 밝은 점)
    bright = cv2.adaptiveThreshold(gray_crop, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -10)
    bright = cv2.bitwise_and(bright, bright, mask=zone_crop)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)

    detections = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 3 or area > 2000:
            continue
        cx, cy = int(centroids[i][0]), int(centroids[i][1])
        ox, oy = cx + cx1, cy + cy1
        zone = "t_zone" if t_crop[cy, cx] == 255 else "butterfly"
        radius = float(np.sqrt(area / np.pi))
        detections.append({
            "class":    "porphyrin",
            "center_x": ox,
            "center_y": oy,
            "radius":   round(radius, 1),
            "area_px":  area,
            "zone":     zone,
        })

    debug_mask = np.zeros((h, w), dtype=np.uint8)
    debug_mask[cy1:cy2, cx1:cx2] = bright

    return detections, debug_mask, t_zone, b_l, b_r


def detect_pores(img, pts):
    """T존+나비존 내 모공 탐지 (cross-polarized, Black Tophat)"""
    h, w = img.shape[:2]

    t_zone, b_l, b_r = build_pore_zones(pts)

    zone_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(zone_mask, [t_zone], 255)
    cv2.fillPoly(zone_mask, [b_l],    255)
    cv2.fillPoly(zone_mask, [b_r],    255)

    # 전처리: 그레이스케일 → median blur(미세 질감 제거) → CLAHE
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray  = cv2.medianBlur(gray, 5)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(32, 32))
    gray  = clahe.apply(gray)

    # Adaptive Threshold: 51×51px 블록 내 로컬 평균보다 C=8 이상 어두운 픽셀 → 모공 후보
    # 전역 기준이 아니라 부위별 밝기에 맞춰 자동 조정 → 이마/볼/코 균일하게 탐지
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,   # 모공(어두운 점) → 255(흰색)
        51, 25                   # blockSize=51px, C=25
    )

    # 1~2px 노이즈 제거
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    # 존 영역만 남기기
    binary = cv2.bitwise_and(binary, binary, mask=zone_mask)

    # 연결 성분 분석으로 개별 모공 추출
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    detections = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 12 or area > 600:         # 너무 작은 노이즈·콧날/그림자 같은 큰 blob 제외
            continue

        # 원형도 필터: 털(눈썹/수염/속눈썹)은 길쭉해서 circularity 낮음, 모공은 둥글어서 높음
        mask_i = (labels == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        perimeter = cv2.arcLength(contours[0], True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        if circularity < 0.45:              # 0.45 미만 = 길쭉한 형태 → 털로 판단
            continue

        cx, cy = int(centroids[i][0]), int(centroids[i][1])
        if cy < 0 or cy >= h or cx < 0 or cx >= w:
            continue
        if zone_mask[cy, cx] == 0:
            continue
        radius = float(np.sqrt(area / np.pi))
        zone = "t_zone" if cv2.pointPolygonTest(t_zone, (float(cx), float(cy)), False) >= 0 else "butterfly"
        detections.append({
            "class":    "pore",
            "center_x": cx,
            "center_y": cy,
            "radius":   round(radius, 1),
            "area_px":  area,
            "zone":     zone,
        })
    return detections, zone_mask

_haar = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)


def imread_u(path):
    return cv2.imdecode(
        np.frombuffer(open(path, "rb").read(), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

def imwrite_u(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        Path(path).write_bytes(buf.tobytes())


def _run_face_landmarker(img_bgr):
    h, w = img_bgr.shape[:2]
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=Path(_LANDMARKER_MODEL).read_bytes()),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with mp_vision.FaceLandmarker.create_from_options(options) as detector:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)
    if not result.face_landmarks:
        return None, h, w
    lm = result.face_landmarks[0]
    pts = np.array([(int(p.x * w), int(p.y * h)) for p in lm], dtype=np.int32)
    return pts, h, w


def _detect_face_rect(gray, min_ratio=0.28):
    h, w = gray.shape
    min_size = int(min(h, w) * min_ratio)
    for scale in [1.1, 1.05, 1.03]:
        for flip in [False, True]:
            g = cv2.flip(gray, 1) if flip else gray
            faces = _haar.detectMultiScale(
                g, scaleFactor=scale, minNeighbors=4,
                minSize=(min_size, min_size), flags=cv2.CASCADE_SCALE_IMAGE
            )
            if len(faces):
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                if fw < min_size or fh < min_size:
                    continue
                if flip:
                    fx = w - fx - fw
                return fx, fy, fw, fh
    return None


def get_face_regions(img, angle="front"):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    pts, h, w = _run_face_landmarker(img)

    if pts is not None:
        xs, ys = pts[:, 0], pts[:, 1]
        fx, fy = int(xs.min()), int(ys.min())
        fw, fh = int(xs.max()) - fx, int(ys.max()) - fy

        oval_pts = pts[_FACE_OVAL]
        hull = cv2.convexHull(oval_pts)
        top_y     = int(hull[:, 0, 1].min())
        extend_up = int(fh * 0.03)
        hull_ext  = hull.copy()
        hull_ext[:, 0, 1] = np.where(
            hull[:, 0, 1] < top_y + fh * 0.06,
            hull[:, 0, 1] - extend_up,
            hull[:, 0, 1]
        )
        cv2.fillPoly(mask, [hull_ext], 255)

        def lmy(idx): return pts[_LM[idx]][1]
        def lmx(idx): return pts[_LM[idx]][0]

        y_top      = lmy("top") - extend_up
        y_brow     = int((lmy("brow_l") + lmy("brow_r")) / 2)
        y_eye      = int((lmy("eye_top_l") + lmy("eye_top_r")) / 2)
        y_nose_tip = lmy("nose_tip") + 8
        y_mouth    = lmy("mouth_top") - 4
        y_chin     = lmy("chin") + 4
        x_face_l   = lmx("face_l")
        x_face_r   = lmx("face_r")
        x_alar_l   = lmx("alar_l")
        x_alar_r   = lmx("alar_r")

        regions = {
            "forehead":    (x_face_l, y_top,   x_face_r, y_brow),
            "nose":        (x_alar_l, y_brow,  x_alar_r, y_nose_tip),
            "left_cheek":  (x_face_l, y_eye,   x_alar_l, y_mouth),
            "right_cheek": (x_alar_r, y_eye,   x_face_r, y_mouth),
            "chin":        (x_face_l, y_mouth, x_face_r, y_chin),
        }

    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rect = _detect_face_rect(gray)
        if rect is None:
            fw = int(w * 0.60); fh = int(h * 0.80)
            fx = 0 if angle == "left" else (w - fw if angle == "right" else (w - fw) // 2)
            fy = int(h * 0.10)
        else:
            fx, fy, fw, fh = rect

        cy_f = fy + int(fh * 0.45)
        if angle == "left":
            cx_f = fx + int(fw * 0.35); ax, ay = int(fw * 0.72), int(fh * 0.47)
        elif angle == "right":
            cx_f = fx + int(fw * 0.65); ax, ay = int(fw * 0.72), int(fh * 0.47)
        else:
            cx_f = fx + fw // 2;        ax, ay = int(fw * 0.42), int(fh * 0.47)
        cv2.ellipse(mask, (cx_f, cy_f), (ax, ay), 0, 0, 360, 255, -1)

        regions = {
            "forehead":    (fx,                fy,                fx + fw,            fy + int(fh * 0.26)),
            "nose":        (fx + int(fw*0.28), fy + int(fh*0.22), fx + int(fw*0.72), fy + int(fh*0.63)),
            "left_cheek":  (fx,                fy + int(fh*0.28), fx + int(fw*0.46), fy + int(fh*0.78)),
            "right_cheek": (fx + int(fw*0.54), fy + int(fh*0.28), fx + fw,            fy + int(fh*0.78)),
            "chin":        (fx + int(fw*0.18), fy + int(fh*0.63), fx + int(fw*0.82), fy + fh),
        }

    return regions, mask, (fx, fy, fw, fh)


def in_face_mask(d, mask):
    cy, cx = d["center_y"], d["center_x"]
    h, w = mask.shape
    if cy < 0 or cy >= h or cx < 0 or cx >= w:
        return False
    return mask[cy, cx] > 0


def load_acne_model():
    print("  여드름 모델 로드 중...")
    pt = hf_hub_download("Tinny-Robot/acne", "acne.pt")
    return YOLO(pt)


def detect_acne(model, img, regions, conf=0.30):
    h_img, w_img = img.shape[:2]
    detections = []
    seen = set()

    for region_name, (rx1, ry1, rx2, ry2) in regions.items():
        rx1, ry1 = max(0, rx1), max(0, ry1)
        rx2, ry2 = min(w_img, rx2), min(h_img, ry2)
        if rx2 <= rx1 or ry2 <= ry1:
            continue

        pw  = int((rx2 - rx1) * 0.10)
        ph  = int((ry2 - ry1) * 0.10)
        cx1 = max(0, rx1 - pw);  cy1 = max(0, ry1 - ph)
        cx2 = min(w_img, rx2 + pw); cy2 = min(h_img, ry2 + ph)

        crop = img[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        res = model(crop, conf=conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        for box, c in zip(res.boxes.xyxy.cpu().numpy(),
                          res.boxes.conf.cpu().numpy()):
            bx1, by1, bx2, by2 = box
            ox1 = int(cx1 + bx1); oy1 = int(cy1 + by1)
            ox2 = int(cx1 + bx2); oy2 = int(cy1 + by2)
            dcx = (ox1 + ox2) // 2
            dcy = (oy1 + oy2) // 2
            if any(abs(dcx-px) < 20 and abs(dcy-py) < 20 for px, py in seen):
                continue
            seen.add((dcx, dcy))
            detections.append({
                "class":      "acne",
                "confidence": round(float(c), 3),
                "center_x":   dcx,
                "center_y":   dcy,
                "area_px":    (ox2 - ox1) * (oy2 - oy1),
                "bbox":       [ox1, oy1, ox2, oy2],
                "region":     region_name,
            })
    return detections


def draw_acne(img, acne_dets, title=""):
    vis = img.copy()
    for d in acne_dets:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), ACNE_COLOR, 4)
        label = f"acne {d['confidence']:.2f} [{d.get('region','')[:3]}]"
        cv2.putText(vis, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, ACNE_COLOR, 3)
    cv2.putText(vis, f"acne:{len(acne_dets)}",
                (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5)
    if title:
        cv2.putText(vis, title, (8, vis.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    h, w = vis.shape[:2]
    return cv2.resize(vis, (w // 4, h // 4))


def draw_pore(img, pore_dets, pts, title="cross_front"):
    vis = img.copy()
    t_zone, b_l, b_r = build_pore_zones(pts)
    overlay = vis.copy()
    cv2.fillPoly(overlay, [t_zone], (200, 230, 255))
    cv2.fillPoly(overlay, [b_l],    (200, 255, 220))
    cv2.fillPoly(overlay, [b_r],    (200, 255, 220))
    cv2.addWeighted(overlay, 0.12, vis, 0.88, 0, vis)
    cv2.polylines(vis, [t_zone], True, (150, 190, 255), 4)
    cv2.polylines(vis, [b_l],    True, (120, 220, 180), 4)
    cv2.polylines(vis, [b_r],    True, (120, 220, 180), 4)
    for d in pore_dets:
        cx, cy = d["center_x"], d["center_y"]
        r = max(int(d["radius"]), 3)
        cv2.circle(vis, (cx, cy), r, PORE_COLOR, 2)
    cv2.putText(vis, f"pore:{len(pore_dets)}",
                (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5)
    if title:
        cv2.putText(vis, title, (8, vis.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    h, w = vis.shape[:2]
    return cv2.resize(vis, (w // 4, h // 4))


def draw_porphyrin(img, porp_dets, t_zone, b_l, b_r, title="uv_front"):
    vis = img.copy()
    cv2.polylines(vis, [t_zone], True, (0, 180, 255), 4)
    cv2.polylines(vis, [b_l],    True, (0, 180, 255), 4)
    cv2.polylines(vis, [b_r],    True, (0, 180, 255), 4)
    for d in porp_dets:
        cx, cy = d["center_x"], d["center_y"]
        r = max(int(d["radius"]), 4)
        cv2.circle(vis, (cx, cy), r, (0, 100, 255), 2)
    cv2.putText(vis, f"porphyrin:{len(porp_dets)}",
                (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5)
    if title:
        cv2.putText(vis, title, (8, vis.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    h, w = vis.shape[:2]
    return cv2.resize(vis, (w // 4, h // 4))


def analyze_subject(subject_dir: Path, acne_model):
    subject_name = subject_dir.name
    print(f"\n{'='*52}")
    print(f"  {subject_name}")
    print(f"{'='*52}")

    all_detections = {}
    img_map = {}
    cross_front_path = None
    uv_front_path    = None

    for f in subject_dir.iterdir():
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        nl = f.name.lower()
        if "open eyes" in nl or "jaw line" in nl:
            continue
        if "cross-polarized light" in nl and "front" in nl:
            cross_front_path = f
        if "uv light" in nl and "front" in nl:
            uv_front_path = f
        if "white light" not in nl:
            continue

        angle = "left" if "left" in nl else ("right" if "right" in nl else "front")
        key = f"white_{angle}"
        if key not in img_map:
            img_map[key] = f

    # 모공용 이미지: cross-polarized front 우선, 없으면 white light front
    pore_img_path = cross_front_path or img_map.get("white_front")

    for key, img_path in sorted(img_map.items()):
        img = imread_u(str(img_path))
        if img is None:
            continue

        angle   = key.split("_")[1]
        regions, face_mask, _ = get_face_regions(img, angle=angle)

        # 여드름 탐지
        acne_dets = detect_acne(acne_model, img, regions, conf=0.30)
        acne_dets = [d for d in acne_dets if in_face_mask(d, face_mask)]

        region_summary = {}
        for d in acne_dets:
            r = d.get("region", "other")
            region_summary[r] = region_summary.get(r, 0) + 1
        print(f"  [{key}] 여드름: {len(acne_dets)}개  {region_summary}")

        subj_dir = OUT_DIR / subject_name
        subj_dir.mkdir(exist_ok=True)

        # white light 이미지 → 여드름만 표시
        vis_acne = draw_acne(img, acne_dets, title=key)
        imwrite_u(str(subj_dir / f"{key}.jpg"), vis_acne)

        all_detections[key] = {"acne": acne_dets, "pore": []}

        # 모공 탐지: front 이미지에서만, cross-polarized 위에 별도 저장
        if angle == "front":
            pts_lm, _, _ = _run_face_landmarker(img)
            if pts_lm is not None and pore_img_path is not None:
                pore_img = imread_u(str(pore_img_path))
                if pore_img is not None:
                    pore_dets, _ = detect_pores(pore_img, pts_lm)
                    light_label = "cross-polarized" if cross_front_path else "white"
                    print(f"  [cross_front] 모공: {len(pore_dets)}개  (광원: {light_label})")
                    vis_pore = draw_pore(pore_img, pore_dets, pts_lm, title="cross_front")
                    imwrite_u(str(subj_dir / "cross_front.jpg"), vis_pore)
                    all_detections[key]["pore"] = pore_dets

            # 포르피린 탐지: UV front, T존만
            if pts_lm is not None and uv_front_path is not None:
                uv_img = imread_u(str(uv_front_path))
                if uv_img is not None:
                    porp_dets, _, t_zone, b_l, b_r = detect_porphyrin(uv_img, pts_lm)
                    print(f"  [uv_front]    포르피린: {len(porp_dets)}개")
                    vis_uv = draw_porphyrin(uv_img, porp_dets, t_zone, b_l, b_r, title="uv_front")
                    imwrite_u(str(subj_dir / "uv_front.jpg"), vis_uv)
                    all_detections[key]["porphyrin"] = porp_dets

    acne_total  = sum(len(v["acne"])      for v in all_detections.values())
    pore_total  = sum(len(v["pore"])      for v in all_detections.values())
    porp_total  = sum(len(v.get("porphyrin", [])) for v in all_detections.values())
    print(f"\n  → 합계: 여드름 {acne_total}개 | 모공 {pore_total}개 | 포르피린 {porp_total}개")

    # 피험자별 JSON 저장
    with open(subj_dir / "detections.json", "w", encoding="utf-8") as f:
        json.dump(all_detections, f, ensure_ascii=False, indent=2, default=str)

    return all_detections


def main():
    evelab_base = Path(r"C:\Users\김상우\OneDrive - 한국외국어대학교\학교\4-1\캡스톤\TL\TL\Evelab data")
    acne_model  = load_acne_model()

    all_results = {}
    for subject_dir in sorted(evelab_base.iterdir()):
        if not subject_dir.is_dir():
            continue
        img_dirs = [d for d in subject_dir.iterdir()
                    if d.is_dir() and ("이미지" in unicodedata.normalize("NFC", d.name)
                                       or "picture" in d.name.lower())]
        if not img_dirs:
            continue
        result = analyze_subject(img_dirs[0], acne_model)
        all_results[subject_dir.name] = result

    print(f"\n{'='*52}")
    print(f"결과 저장: {OUT_DIR}")
    print(f"{'='*52}")


if __name__ == "__main__":
    main()
