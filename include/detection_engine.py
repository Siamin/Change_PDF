import cv2
import numpy as np

from .constants import (
    SIFT_RATIO, MIN_INLIERS, MIN_MATCHES,
    RANSAC_THRESHOLD, ASPECT_TOLERANCE,
    MIN_AREA_RATIO, MAX_AREA_RATIO, MAX_PER_PAGE,
)


class DetectionEngine:

    def detect_on_page(self, page_gray, ref_gray):
        results = []
        try:
            ph, pw = page_gray.shape[:2]
            rh, rw = ref_gray.shape[:2]

            sift = cv2.SIFT_create(nfeatures=5000)
            kp_r, des_r = sift.detectAndCompute(ref_gray, None)
            kp_p, des_p = sift.detectAndCompute(page_gray, None)

            if des_r is None or des_p is None:
                return results
            if len(kp_r) < 8 or len(kp_p) < 8:
                print(f"      ref kp: {len(kp_r)}, page kp: {len(kp_p)}")
                return results

            print(f"      ref kp: {len(kp_r)}, page kp: {len(kp_p)}")

            bf = cv2.BFMatcher(cv2.NORM_L2)
            raw = bf.knnMatch(des_r, des_p, k=2)

            good = []
            for pair in raw:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < SIFT_RATIO * n.distance:
                    good.append(m)

            print(f"      good matches: {len(good)}")
            if len(good) < MIN_MATCHES:
                return results

            ref_aspect = rw / float(rh)
            active = good[:]

            for it in range(MAX_PER_PAGE):
                if len(active) < MIN_MATCHES:
                    break

                src = np.float32([
                    kp_r[m.queryIdx].pt for m in active
                ]).reshape(-1, 1, 2)
                dst = np.float32([
                    kp_p[m.trainIdx].pt for m in active
                ]).reshape(-1, 1, 2)

                H, mask = cv2.findHomography(
                    src, dst, cv2.RANSAC, RANSAC_THRESHOLD
                )
                if H is None or mask is None:
                    break

                inl = mask.ravel().astype(bool)
                n_inl = int(inl.sum())
                print(f"      iter {it+1}: inliers={n_inl}")

                if n_inl < MIN_INLIERS:
                    break

                corners = np.float32([
                    [0, 0], [rw - 1, 0],
                    [rw - 1, rh - 1], [0, rh - 1],
                ]).reshape(-1, 1, 2)
                tf = cv2.perspectiveTransform(corners, H)
                pts = tf.reshape(-1, 2)

                if not np.isfinite(pts).all():
                    active = [
                        m for i, m in enumerate(active) if not inl[i]
                    ]
                    continue

                x1 = int(np.floor(pts[:, 0].min()))
                y1 = int(np.floor(pts[:, 1].min()))
                x2 = int(np.ceil(pts[:, 0].max()))
                y2 = int(np.ceil(pts[:, 1].max()))

                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(pw, x2); y2 = min(ph, y2)

                if x2 <= x1 or y2 <= y1:
                    active = [
                        m for i, m in enumerate(active) if not inl[i]
                    ]
                    continue

                bw = x2 - x1
                bh = y2 - y1
                ar = (bw * bh) / float(pw * ph)

                if ar < MIN_AREA_RATIO or ar > MAX_AREA_RATIO:
                    active = [
                        m for i, m in enumerate(active) if not inl[i]
                    ]
                    continue

                det_aspect = bw / float(bh)
                if abs(det_aspect - ref_aspect) / ref_aspect > ASPECT_TOLERANCE:
                    active = [
                        m for i, m in enumerate(active) if not inl[i]
                    ]
                    continue

                print(f"        ACCEPT bbox=({x1},{y1},{x2},{y2})")
                results.append((x1, y1, x2, y2))

                active = [
                    m for i, m in enumerate(active) if not inl[i]
                ]

        except Exception as e:
            print(f"      SIFT error: {e}")

        return results