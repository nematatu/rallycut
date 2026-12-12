"""YOLOv8n ONNX person detection and resumable chunked video scanning."""

import re
import time
from pathlib import Path

import numpy as np

from .config import DEFAULT_MODEL_PATH

MAX_BOXES = 14
DEFAULT_BLOCK_SEC = 300.0


def _letterbox(img, size=640):
    import cv2

    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, r, left, top


def _nms(boxes, scores, iou_thr):
    idx = np.argsort(-scores)
    keep = []
    while len(idx):
        i = idx[0]
        keep.append(i)
        if len(idx) == 1:
            break
        rest = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(1e-6, area_i + area_r - inter)
        idx = rest[iou < iou_thr]
    return keep


class YoloOnnx:
    """YOLOv8n person detector backed by ONNXRuntime (auto-selects CUDA if available)."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, prefer_gpu=True):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            print("YOLO: using CUDAExecutionProvider", flush=True)
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        self.in_name = self.sess.get_inputs()[0].name

    def detect_persons(self, img, conf_thr=0.35):
        """Return list of ``(x1, y1, x2, y2, conf)`` in original pixel coordinates."""
        canvas, r, dx, dy = _letterbox(img)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        out = self.sess.run(None, {self.in_name: blob[None]})[0]  # (1, 84, 8400)
        pred = out[0].T  # (8400, 84)
        scores = pred[:, 4]  # class 0 = person
        mask = scores > conf_thr
        if not mask.any():
            return []
        boxes = pred[mask][:, :4]
        sc = scores[mask]
        xyxy = np.stack(
            [
                boxes[:, 0] - boxes[:, 2] / 2,
                boxes[:, 1] - boxes[:, 3] / 2,
                boxes[:, 0] + boxes[:, 2] / 2,
                boxes[:, 1] + boxes[:, 3] / 2,
            ],
            axis=1,
        )
        keep = _nms(xyxy, sc, 0.45)
        res = []
        h_img, w_img = img.shape[:2]
        for i in keep:
            x1, y1, x2, y2 = xyxy[i]
            x1 = int(max(0, (x1 - dx) / r))
            y1 = int(max(0, (y1 - dy) / r))
            x2 = int(min(w_img, (x2 - dx) / r))
            y2 = int(min(h_img, (y2 - dy) / r))
            if x2 - x1 >= 12 and y2 - y1 >= 24:
                res.append((x1, y1, x2, y2, float(sc[i])))
        return res


def detect_segment(video, out_path, yolo, fps=3.0, conf=0.30, t0=0.0, t1=None):
    """Run person detection over ``[t0, t1]`` and save compressed npz."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if t0 > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    step = max(1, int(round(src_fps / fps)))
    f0 = int(round(t0 * src_fps))
    f1 = total if t1 is None else min(total, int(round(t1 * src_fps)))
    n_alloc = (f1 - f0) // step + 2
    boxes = np.zeros((n_alloc, MAX_BOXES, 5), np.float32)
    counts = np.zeros(n_alloc, np.int32)
    times = np.zeros(n_alloc, np.float32)
    i = 0
    fi = f0
    while fi < f1:
        ok, frame = cap.read()
        if not ok:
            break
        if (fi - f0) % step == 0:
            dets = yolo.detect_persons(frame, conf_thr=conf)
            dets = sorted(dets, key=lambda d: -d[4])[:MAX_BOXES]
            for j, d in enumerate(dets):
                boxes[i, j] = d
            counts[i] = len(dets)
            times[i] = fi / src_fps
            i += 1
            if i % 500 == 0:
                print(f"  {i} frames ({times[i - 1]:.0f}s)", flush=True)
        fi += 1
    cap.release()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, boxes=boxes[:i], counts=counts[:i], times=times[:i])
    return i


def detect_video_chunks(
    video,
    work_dir,
    dur,
    t1=None,
    fps=3.0,
    block_sec=DEFAULT_BLOCK_SEC,
    model_path=DEFAULT_MODEL_PATH,
):
    """Run resumable chunked YOLO detection and return concatenated detections dict."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    end = dur if t1 is None else min(t1, dur)
    n_blocks = int(np.ceil(end / block_sec))
    yolo = None
    chunk_paths = []
    for i in range(n_blocks):
        out = work_dir / f"det_{i:03d}.npz"
        chunk_paths.append(out)
        if out.exists():
            print(f"detect block {i}: exists, skip", flush=True)
            continue
        if yolo is None:
            yolo = YoloOnnx(model_path=model_path)
        bt0, bt1 = i * block_sec, min((i + 1) * block_sec, end)
        t_start = time.time()
        detect_segment(video, out, yolo, fps=fps, conf=0.30, t0=bt0, t1=bt1)
        print(
            f"detect block {i} [{bt0:.0f}-{bt1:.0f}s] {time.time() - t_start:.0f}s",
            flush=True,
        )
    return load_chunks(chunk_paths)


def load_chunks(paths):
    """Load and concatenate ordered ``det_*.npz`` chunk files."""
    files = sorted(
        [Path(p) for p in paths],
        key=lambda f: int(re.search(r"_(\d+)\.npz$", f.name).group(1)),
    )
    if not files:
        raise FileNotFoundError("No detection chunk files found")
    boxes, counts, times = [], [], []
    for f in files:
        d = np.load(f)
        boxes.append(d["boxes"])
        counts.append(d["counts"])
        times.append(d["times"])
    return {
        "boxes": np.concatenate(boxes),
        "counts": np.concatenate(counts),
        "times": np.concatenate(times),
    }
