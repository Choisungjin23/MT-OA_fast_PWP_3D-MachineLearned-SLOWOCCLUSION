import os, re, glob, sys, bisect, signal
import cv2
import numpy as np
import pandas as pd

# ============================
# 설정
# ============================
DATA_DIR = "recordings/session_kendama"   # <-- 여기만 바꿔
RGB_DIR  = os.path.join(DATA_DIR, "rgb")
MSK_DIR  = os.path.join(DATA_DIR, "mask")
META_CSV = os.path.join(DATA_DIR, "meta.csv")

OUT_ANN  = os.path.join(DATA_DIR, "annotations.csv")
OUT_PERF = os.path.join(DATA_DIR, "per_frame_errors.csv")
OUT_SUM  = os.path.join(DATA_DIR, "metrics_summary.csv")

# HRLU 순서 고정
POINT_NAMES = ["H", "R", "L", "U"]  # H:Top, R:Right, L:Left, U:Bottom

# 마스크 HRLU를 자동으로 뽑고 싶으면 True (GT만 클릭)
AUTO_MASK_POINTS = False

# Recovery 파라미터(선택)
TAU_RECOVER = 5.0   # px
K_RECOVER   = 5     # 연속 K프레임

# ============================
# 유틸
# ============================
def extract_frame_id(path: str) -> int:
    m = re.search(r"frame_(\d+)\.png$", os.path.basename(path))
    if not m:
        raise ValueError(f"Bad filename: {path}")
    return int(m.group(1))

def overlay_mask(rgb_bgr, mask_u8, alpha=0.35):
    """mask 영역을 빨간색 반투명으로 오버레이(보기용)"""
    overlay = rgb_bgr.copy()
    red = np.zeros_like(overlay)
    red[..., 2] = 255
    idx = mask_u8 > 0
    overlay[idx] = cv2.addWeighted(overlay[idx], 1 - alpha, red[idx], alpha, 0)
    return overlay

def mask_extreme_points(mask_u8):
    """
    mask의 nonzero 픽셀을 이용해 HRLU extreme 점을 자동 추출.
    H: y 최소, U: y 최대, L: x 최소, R: x 최대
    여러 픽셀이 걸리면 해당 라인의 중앙값으로 안정화.
    """
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return None

    y_min = ys.min()
    xs_top = xs[ys == y_min]
    x_h = int(np.median(xs_top)); y_h = int(y_min)

    y_max = ys.max()
    xs_bot = xs[ys == y_max]
    x_u = int(np.median(xs_bot)); y_u = int(y_max)

    x_min = xs.min()
    ys_left = ys[xs == x_min]
    x_l = int(x_min); y_l = int(np.median(ys_left))

    x_max = xs.max()
    ys_right = ys[xs == x_max]
    x_r = int(x_max); y_r = int(np.median(ys_right))

    return [(x_h, y_h), (x_r, y_r), (x_l, y_l), (x_u, y_u)]

def compute_frame_error(mask_pts, gt_pts):
    d = []
    for (mx, my), (gx, gy) in zip(mask_pts, gt_pts):
        d.append(float(np.hypot(gx - mx, gy - my)))
    return d, float(np.mean(d))

def load_meta(meta_csv):
    if os.path.exists(meta_csv):
        meta = pd.read_csv(meta_csv)
        if "frame_id" not in meta.columns:
            raise ValueError("meta.csv에 frame_id 컬럼이 필요합니다.")
    else:
        meta = pd.DataFrame(columns=["frame_id", "t_glfw", "ratio", "isOccluded", "level"])
    return meta.set_index("frame_id", drop=False)

def build_frame_pairs(rgb_dir, msk_dir):
    rgb_files = glob.glob(os.path.join(rgb_dir, "frame_*.png"))
    msk_files = glob.glob(os.path.join(msk_dir, "frame_*.png"))

    rgb_map = {}
    for p in rgb_files:
        try:
            fid = extract_frame_id(p)
            rgb_map[fid] = p
        except:
            pass

    msk_map = {}
    for p in msk_files:
        try:
            fid = extract_frame_id(p)
            msk_map[fid] = p
        except:
            pass

    fids = sorted(set(rgb_map.keys()) & set(msk_map.keys()))
    frames = [(fid, rgb_map[fid], msk_map[fid]) for fid in fids]
    return frames

def make_columns():
    cols = ["frame_id", "t_glfw", "ratio", "isOccluded", "level", "e_mean"]
    for name in POINT_NAMES:
        cols += [f"{name}_mx", f"{name}_my", f"{name}_gx", f"{name}_gy", f"{name}_d"]
    return cols

COLS = make_columns()

def load_existing_annotations(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "frame_id" not in df.columns:
            return pd.DataFrame(columns=COLS).set_index("frame_id", drop=False)
        for c in COLS:
            if c not in df.columns:
                df[c] = np.nan
        df = df[COLS]
        return df.set_index("frame_id", drop=False)
    else:
        return pd.DataFrame(columns=COLS).set_index("frame_id", drop=False)

def is_row_complete(row) -> bool:
    for name in POINT_NAMES:
        mx = row.get(f"{name}_mx", np.nan); my = row.get(f"{name}_my", np.nan)
        gx = row.get(f"{name}_gx", np.nan); gy = row.get(f"{name}_gy", np.nan)
        if np.isnan(mx) or np.isnan(my) or np.isnan(gx) or np.isnan(gy):
            return False
    return True

def labeled_fid_set(ann_df):
    s = set()
    if len(ann_df) == 0:
        return s
    for fid in ann_df.index:
        row = ann_df.loc[fid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if is_row_complete(row):
            s.add(int(fid))
    return s

def atomic_save_csv(df: pd.DataFrame, path: str):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

def make_side_by_side(rgb, overlay):
    # RGB(좌) + Overlay(우)
    return np.hstack([rgb, overlay])

def draw_points_both(img, pts, color, prefix, w):
    # 좌/우 둘 다 표시(우측은 x+w)
    for i, (x, y) in enumerate(pts):
        name = POINT_NAMES[i]
        cv2.circle(img, (x, y), 6, color, -1)
        cv2.putText(img, f"{prefix}-{name}", (x+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        cv2.circle(img, (x+w, y), 6, color, -1)
        cv2.putText(img, f"{prefix}-{name}", (x+w+8, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def draw_ui(display, fid, mode, mask_pts, gt_pts, already_done, labeled_count, total_count, w):
    img = display.copy()

    progress = f"Labeled: {labeled_count}/{total_count}"
    cv2.putText(img, f"Frame {fid} | Order: H->R->L->U | AUTO_MASK={AUTO_MASK_POINTS} | {progress}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

    keys = "Keys: [u] undo  [r] reset  [n] next  [p] prev  [e] redo  [c] next-unlabeled  [g] goto  [l] log  [q] quit"
    cv2.putText(img, keys, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)

    if already_done and mode == "done":
        cv2.putText(img, "Already annotated. Press [e] to redo, [n] next, [p] prev, [g] goto.",
                    (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2, cv2.LINE_AA)
    else:
        if mode == "mask":
            need = 4 - len(mask_pts)
            nxt = POINT_NAMES[len(mask_pts)] if len(mask_pts) < 4 else "-"
            cv2.putText(img, f"Click MASK point: {nxt} (remaining {need})",
                        (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
        elif mode == "gt":
            need = 4 - len(gt_pts)
            nxt = POINT_NAMES[len(gt_pts)] if len(gt_pts) < 4 else "-"
            cv2.putText(img, f"Click GT point: {nxt} (remaining {need})",
                        (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)

    # 포인트(좌/우 둘 다) 표시
    draw_points_both(img, mask_pts, (0,255,255), "M", w)
    draw_points_both(img, gt_pts,   (255,255,0), "G", w)

    if (len(mask_pts) == 4 and len(gt_pts) == 4 and not (already_done and mode == "done")):
        d, e = compute_frame_error(mask_pts, gt_pts)
        cv2.putText(img, f"Done! mean error = {e:.2f}px (auto-save & next)",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

    # 분할선
    cv2.line(img, (w, 0), (w, img.shape[0]-1), (255,255,255), 1)
    cv2.putText(img, "RGB", (10, img.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(img, "RGB+MASK", (w+10, img.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    return img

def auc(df):
    if "t_glfw" in df.columns and df["t_glfw"].notna().sum() >= 2:
        t = df["t_glfw"].to_numpy()
        e = df["e_mean"].to_numpy()
        return float(np.trapz(e, t))
    return float(df["e_mean"].sum())

def finalize_and_save():
    # annotations 기반으로 요약 저장 (중간 종료에도 안전)
    if os.path.exists(OUT_ANN):
        ann = pd.read_csv(OUT_ANN)
    else:
        ann = pd.DataFrame(columns=COLS)

    if len(ann) == 0:
        print("[FINALIZE] 라벨이 없습니다. per_frame/summary 저장 생략.")
        return

    perf = ann[["frame_id","t_glfw","ratio","isOccluded","level","e_mean"]].copy()
    perf.to_csv(OUT_PERF, index=False)
    print("[FINALIZE] Saved:", os.path.abspath(OUT_PERF))

    occ = ann[ann.get("isOccluded", 0) == 1].copy()
    allw = ann.copy()

    summary = {}
    summary["N_total"] = int(len(allw))
    summary["E_peak_all_px"] = float(allw["e_mean"].max())
    summary["E_auc_all"]  = auc(allw)
    summary["E_mean_all_px"] = float(allw["e_mean"].mean())

    if len(occ) > 0:
        summary["N_occ"] = int(len(occ))
        summary["E_peak_occ_px"] = float(occ["e_mean"].max())
        summary["E_auc_occ"]  = auc(occ)
        summary["E_mean_occ_px"] = float(occ["e_mean"].mean())
    else:
        summary["N_occ"] = 0
        summary["E_peak_occ_px"] = np.nan
        summary["E_auc_occ"]  = np.nan
        summary["E_mean_occ_px"] = np.nan

    pd.DataFrame([summary]).to_csv(OUT_SUM, index=False)
    print("[FINALIZE] Saved:", os.path.abspath(OUT_SUM))

# ============================
# 로드
# ============================
if not os.path.isdir(RGB_DIR) or not os.path.isdir(MSK_DIR):
    raise RuntimeError(f"RGB_DIR/MSK_DIR 폴더가 없습니다:\n  {os.path.abspath(RGB_DIR)}\n  {os.path.abspath(MSK_DIR)}")

meta = load_meta(META_CSV)
frames = build_frame_pairs(RGB_DIR, MSK_DIR)
if not frames:
    raise RuntimeError("rgb/mask 프레임을 찾지 못했습니다. 경로/파일명(frame_XXXX.png) 확인!")

ann_df = load_existing_annotations(OUT_ANN)
labeled_set = labeled_fid_set(ann_df)

fids_sorted = [fid for fid, _, _ in frames]

def fid_to_index(fid: int) -> int:
    # 존재하면 그 인덱스, 없으면 가장 가까운 쪽
    pos = bisect.bisect_left(fids_sorted, fid)
    if pos <= 0:
        return 0
    if pos >= len(fids_sorted):
        return len(fids_sorted)-1
    # pos-1 vs pos 중 가까운 쪽
    if abs(fids_sorted[pos] - fid) < abs(fid - fids_sorted[pos-1]):
        return pos
    return pos-1

def next_unlabeled_index(start_idx=0) -> int:
    for i in range(start_idx, len(frames)):
        fid = frames[i][0]
        if fid not in labeled_set:
            return i
    return min(start_idx, len(frames)-1)

# ============================
# 시작 프레임 선택 (resume / goto)
# ============================
start_fid = None
if len(sys.argv) >= 2:
    try:
        start_fid = int(sys.argv[1])
    except:
        start_fid = None

if start_fid is None:
    try:
        s = input("Start frame id? (Enter=resume): ").strip()
        if s:
            start_fid = int(s)
    except:
        start_fid = None

if start_fid is None:
    start_idx = next_unlabeled_index(0)
    print(f"[START] Resume -> first unlabeled frame_id={frames[start_idx][0]}")
else:
    start_idx = fid_to_index(start_fid)
    print(f"[START] Goto request frame_id={start_fid} -> actual frame_id={frames[start_idx][0]}")

# ============================
# 상태
# ============================
state = {
    "frame_idx": start_idx,
    "running": True,
    "mode": "gt" if AUTO_MASK_POINTS else "mask",
    "mask_pts": [],
    "gt_pts": [],
    "fid": None,
    "rgb": None,
    "msk": None,
    "display": None,
    "already_done": False,
}

def reset_points_for_frame(msk_u8=None):
    state["gt_pts"] = []
    if AUTO_MASK_POINTS:
        pts = mask_extreme_points(msk_u8) if msk_u8 is not None else None
        state["mask_pts"] = pts if pts is not None else []
        state["mode"] = "gt"
    else:
        state["mask_pts"] = []
        state["mode"] = "mask"

def undo_last():
    if state["mode"] == "gt":
        if state["gt_pts"]:
            state["gt_pts"].pop()
            return
        if not AUTO_MASK_POINTS and state["mask_pts"]:
            state["mode"] = "mask"
            state["mask_pts"].pop()
            return
    else:
        if state["mask_pts"]:
            state["mask_pts"].pop()
            return

def goto_index(new_idx):
    state["frame_idx"] = max(0, min(new_idx, len(frames)-1))

def goto_fid(fid):
    goto_index(fid_to_index(fid))

def load_frame():
    fid, rgb_path, msk_path = frames[state["frame_idx"]]

    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
    if rgb is None or msk is None:
        return False

    ov = overlay_mask(rgb, msk, alpha=0.35)
    display = make_side_by_side(rgb, ov)

    state["fid"] = fid
    state["rgb"] = rgb
    state["msk"] = msk
    state["display"] = display

    # 이미 완료 라벨이면 표시만 하고 done
    if fid in ann_df.index:
        row = ann_df.loc[fid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if is_row_complete(row):
            mask_pts = []
            gt_pts = []
            for name in POINT_NAMES:
                mask_pts.append((int(row[f"{name}_mx"]), int(row[f"{name}_my"])))
                gt_pts.append((int(row[f"{name}_gx"]), int(row[f"{name}_gy"])))
            state["mask_pts"] = mask_pts
            state["gt_pts"] = gt_pts
            state["mode"] = "done"
            state["already_done"] = True
            return True

    state["already_done"] = False
    reset_points_for_frame(msk)
    return True

def save_current_annotation():
    global ann_df, labeled_set

    fid = state["fid"]
    d, e = compute_frame_error(state["mask_pts"], state["gt_pts"])

    if fid in meta.index:
        rowm = meta.loc[fid]
        t_glfw = float(rowm.get("t_glfw", np.nan))
        ratio  = float(rowm.get("ratio", np.nan))
        isOcc  = int(rowm.get("isOccluded", 0)) if "isOccluded" in rowm else 0
        lvl    = int(rowm.get("level", -1)) if "level" in rowm else -1
    else:
        t_glfw, ratio, isOcc, lvl = np.nan, np.nan, 0, -1

    out = {
        "frame_id": fid,
        "t_glfw": t_glfw,
        "ratio": ratio,
        "isOccluded": isOcc,
        "level": lvl,
        "e_mean": e,
    }
    for i, name in enumerate(POINT_NAMES):
        mx, my = state["mask_pts"][i]
        gx, gy = state["gt_pts"][i]
        out[f"{name}_mx"] = mx
        out[f"{name}_my"] = my
        out[f"{name}_gx"] = gx
        out[f"{name}_gy"] = gy
        out[f"{name}_d"]  = d[i]

    # overwrite 저장(중복/redo 안전)
    ann_df.loc[fid, COLS] = [out.get(c, np.nan) for c in COLS]
    ann_df.sort_index(inplace=True)
    atomic_save_csv(ann_df.reset_index(drop=True), OUT_ANN)

    labeled_set = labeled_fid_set(ann_df)

    print(f"[SAVED] frame_id={fid} -> {os.path.abspath(OUT_ANN)}  (labeled {len(labeled_set)}/{len(frames)})")

def handle_sigint(sig, frame):
    print("\n[CTRL+C] 안전 종료합니다. (창을 닫고 summary 저장까지 수행)")
    state["running"] = False

signal.signal(signal.SIGINT, handle_sigint)

# ============================
# OpenCV Window + Mouse
# ============================
WIN = "Annotator (RGB | RGB+MASK)"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

def mouse_cb(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    if state["mode"] == "done":
        return

    # 좌/우 어디 클릭해도 좌표를 원본(rgb) 기준으로 통일
    h, w_total = state["display"].shape[:2]
    w = w_total // 2
    x0 = x if x < w else x - w

    if state["mode"] == "mask":
        if len(state["mask_pts"]) < 4:
            state["mask_pts"].append((x0, y))
            if len(state["mask_pts"]) == 4:
                state["mode"] = "gt"
    elif state["mode"] == "gt":
        if len(state["gt_pts"]) < 4:
            state["gt_pts"].append((x0, y))

cv2.setMouseCallback(WIN, mouse_cb)

# ============================
# 메인 루프
# ============================
print("[PATH] DATA_DIR:", os.path.abspath(DATA_DIR))
print("[PATH] OUT_ANN :", os.path.abspath(OUT_ANN))
print("[PATH] OUT_PERF:", os.path.abspath(OUT_PERF))
print("[PATH] OUT_SUM :", os.path.abspath(OUT_SUM))

while state["running"]:
    if not load_frame():
        print("프레임 로드 실패:", state["frame_idx"])
        goto_index(state["frame_idx"] + 1)
        continue

    fid = state["fid"]
    disp = state["display"]
    w = disp.shape[1] // 2

    while state["running"]:
        labeled_count = len(labeled_set)
        total_count = len(frames)

        ui = draw_ui(
            disp, fid,
            state["mode"],
            state["mask_pts"], state["gt_pts"],
            already_done=state["already_done"],
            labeled_count=labeled_count,
            total_count=total_count,
            w=w
        )
        cv2.imshow(WIN, ui)
        key = cv2.waitKey(20) & 0xFF

        # 완료되면 자동 저장 후 다음 프레임
        if (state["mode"] != "done"
            and len(state["mask_pts"]) == 4
            and len(state["gt_pts"]) == 4):
            save_current_annotation()
            goto_index(state["frame_idx"] + 1)
            break

        if key == 255:
            continue

        if key == ord('q'):
            state["running"] = False
            break
        elif key == ord('u'):
            undo_last()
        elif key == ord('r'):
            reset_points_for_frame(state["msk"])
            state["already_done"] = False
        elif key == ord('n'):
            goto_index(state["frame_idx"] + 1)
            break
        elif key == ord('p'):
            goto_index(state["frame_idx"] - 1)
            break
        elif key == ord('e'):
            # redo
            state["already_done"] = False
            reset_points_for_frame(state["msk"])
        elif key == ord('c'):
            # next unlabeled
            nxt = next_unlabeled_index(state["frame_idx"] + 1)
            goto_index(nxt)
            break
        elif key == ord('l'):
            print(f"[PROGRESS] labeled {len(labeled_set)}/{len(frames)} | current frame_id={fid} (idx={state['frame_idx']})")
        elif key == ord('g'):
            # goto frame id by terminal input
            try:
                target = input("\nGo to frame id: ").strip()
                if target:
                    goto_fid(int(target))
                    break
            except Exception as ex:
                print("[GOTO] 입력 실패:", ex)

cv2.destroyAllWindows()

# 종료 시 요약 저장
finalize_and_save()
print("Done.")
