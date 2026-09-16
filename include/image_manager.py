import os
import cv2
import numpy as np
import fitz

from .constants import (
    RENDER_DPI, REPLACE_DPI,
    CREATE_DEBUG_IMAGES,
)
from .input_utils import InputUtils
from .detection_engine import DetectionEngine


class PDFImageManager:

    def __init__(self, doc):
        self.doc = doc
        self.detector = DetectionEngine()
        self.report = {
            "pages_scanned": 0,
            "pages_with_matches": 0,
            "matches": 0,
            "removed": 0,
            "replaced": 0,
            "reconstructed": 0,
            "vector_regions_reconstructed": 0,
            "underlying_images_deleted": 0,
            "debug_images": 0,
        }

    # ---------- render ----------
    @staticmethod
    def _render_page(page, dpi):
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        ).copy()
        if pix.n == 4:
            return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        return img

    # ---------- background sampling ----------
    @staticmethod
    def _sample_bg(page_rgb, bbox, pad=40):
        x1, y1, x2, y2 = bbox
        h, w = page_rgb.shape[:2]
        samples = []

        strips = [
            (max(0, x1 - pad), max(0, y1 - pad),
             min(w, x2 + pad), max(1, y1 - 5)),
            (max(0, x1 - pad), min(h - 1, y2 + 5),
             min(w, x2 + pad), min(h, y2 + pad)),
            (max(0, x1 - pad), max(0, y1 - pad),
             max(1, x1 - 5), min(h, y2 + pad)),
            (min(w - 1, x2 + 5), max(0, y1 - pad),
             min(w, x2 + pad), min(h, y2 + pad)),
        ]
        for rx1, ry1, rx2, ry2 in strips:
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            region = page_rgb[ry1:ry2, rx1:rx2]
            if region.size == 0:
                continue
            samples.append(region.reshape(-1, 3))

        if not samples:
            return (255, 255, 255)

        all_px = np.concatenate(samples, axis=0)
        if all_px.size == 0:
            return (255, 255, 255)

        brightness = all_px.sum(axis=1)
        thr = np.percentile(brightness, 40)
        light = all_px[brightness >= thr]
        if light.size == 0:
            light = all_px

        median = np.median(light, axis=0)
        return tuple(int(np.clip(v, 0, 255)) for v in median)

    # ---------- process ----------
    def process(self, reference_path, debug_dir):
        data = np.fromfile(reference_path, dtype=np.uint8)
        ref_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if ref_bgr is None:
            print("Cannot decode reference.")
            return self.report

        ref_gray = cv2.GaussianBlur(
            cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0
        )
        print(f"Reference size: {ref_bgr.shape[1]}x{ref_bgr.shape[0]}")

        if CREATE_DEBUG_IMAGES and debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

        # Build new output document
        src_doc = self.doc
        out_doc = fitz.open()

        for page_index in range(len(src_doc)):
            src_page = src_doc[page_index]
            self.report["pages_scanned"] += 1
            print(f"\n--- PAGE {page_index + 1} ---")

            rect = src_page.rect
            pw, ph = rect.width, rect.height

            page_rgb_detect = self._render_page(src_page, RENDER_DPI)
            page_gray = cv2.GaussianBlur(
                cv2.cvtColor(page_rgb_detect, cv2.COLOR_RGB2GRAY), (3, 3), 0
            )
            bboxes = self.detector.detect_on_page(page_gray, ref_gray)

            if not bboxes:
                print("  no detection -> copy original page")
                out_doc.insert_pdf(
                    src_doc, from_page=page_index, to_page=page_index
                )
                continue

            self.report["pages_with_matches"] += 1
            self.report["matches"] += len(bboxes)
            print(f"  detections: {len(bboxes)} -> rasterize page")

            page_rgb_final = self._render_page(src_page, REPLACE_DPI)
            scale = REPLACE_DPI / float(RENDER_DPI)

            for i, (x1, y1, x2, y2) in enumerate(bboxes, 1):
                bg = self._sample_bg(page_rgb_detect, (x1, y1, x2, y2))
                print(f"  #{i} bbox=({x1},{y1},{x2},{y2})  BG_RGB={bg}")

                sx1 = int(round(x1 * scale))
                sy1 = int(round(y1 * scale))
                sx2 = int(round(x2 * scale))
                sy2 = int(round(y2 * scale))

                sx1 = max(0, sx1)
                sy1 = max(0, sy1)
                sx2 = min(page_rgb_final.shape[1], sx2)
                sy2 = min(page_rgb_final.shape[0], sy2)

                cv2.rectangle(
                    page_rgb_final,
                    (sx1, sy1),
                    (sx2, sy2),
                    bg,
                    -1,
                )
                self.report["reconstructed"] += 1

            # Debug image
            if CREATE_DEBUG_IMAGES and debug_dir:
                dbg_path = os.path.join(
                    debug_dir, f"page_{page_index+1:04d}.png"
                )
                cv2.imwrite(
                    dbg_path,
                    cv2.cvtColor(page_rgb_final, cv2.COLOR_RGB2BGR),
                )
                self.report["debug_images"] += 1

            # Encode & place as new page
            bgr = cv2.cvtColor(page_rgb_final, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(
                ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            if not ok:
                print("  JPEG encode failed, copy original page")
                out_doc.insert_pdf(
                    src_doc, from_page=page_index, to_page=page_index
                )
                continue

            new_page = out_doc.new_page(width=pw, height=ph)
            new_page.insert_image(
                new_page.rect,
                stream=encoded.tobytes(),
                keep_proportion=False,
                overlay=True,
            )
            self.report["removed"] += 1

        # Close source doc, replace with new one
        src_doc.close()

        # Reassign: self.doc must point to new doc
        # Since PDFEditor manages self.doc externally, we return the new doc
        self.new_doc = out_doc
        return self.report

    # ---------- interactive ----------
    def interactively_process(self, debug_dir):
        if not InputUtils.ask_yes_no("Delete/replace any image or logo?"):
            return self.report

        reference_path = InputUtils.ask_existing_file(
            "Reference image path: "
        )
        return self.process(reference_path, debug_dir)