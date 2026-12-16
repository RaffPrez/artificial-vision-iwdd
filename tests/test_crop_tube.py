"""Unit test per il motore Actor-Centric Crop-Tube (src/crop_tube.py)."""

from __future__ import annotations

import unittest
import numpy as np

from src.crop_tube import (
    build_chunk_tubes,
    compute_motion_roi,
    compute_tube_roi,
    crop_clip_to_roi,
    localize_dropped_object_in_roi,
)
from src.detector_tracker import TrackedObject


class TestCropTube(unittest.TestCase):
    def test_compute_tube_roi_square_and_clamped(self) -> None:
        boxes = [(10, 20, 60, 120), (15, 22, 65, 122)]
        x1, y1, x2, y2 = compute_tube_roi(boxes, frame_w=640, frame_h=360, scale=2.4)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 640)
        self.assertLessEqual(y2, 360)
        self.assertLessEqual(abs((x2 - x1) - (y2 - y1)), 2)

    def test_build_chunk_tubes_and_crop(self) -> None:
        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(16)]
        # Movimento simulato nella regione dell'attore #1
        for i in range(8, 16):
            frames[i][80:140, 100:160] = 200
        tracks = [
            [
                TrackedObject(track_id=1, cls_id=0, label="person", conf=0.9, xyxy=(100, 80, 150, 160)),
                TrackedObject(track_id=2, cls_id=2, label="car", conf=0.8, xyxy=(200, 100, 280, 160)),
            ]
            for _ in range(16)
        ]
        tubes = build_chunk_tubes(frames, tracks, max_actors=2, include_full_frame=True)
        self.assertEqual(len(tubes), 3)  # 2 attori + full_frame
        self.assertEqual(tubes[0].track_id, 1)  # persona in movimento prima
        cropped = crop_clip_to_roi(frames, tubes[0].roi, img_size=224)
        self.assertEqual(len(cropped), 16)
        self.assertEqual(cropped[0].shape, (224, 224, 3))

    def test_localize_dropped_object_in_roi(self) -> None:
        frames = [np.full((240, 320, 3), 50, dtype=np.uint8) for _ in range(16)]
        # Oggetto nuovo lasciato a terra negli ultimi 5 frame fuori dalla box dell'attore
        for i in range(11, 16):
            frames[i][160:185, 140:170] = 220
        box = localize_dropped_object_in_roi(
            frames, roi=(80, 60, 240, 220), actor_final_box=(90, 70, 130, 150)
        )
        self.assertIsNotNone(box)
        assert box is not None
        self.assertLess(box[0], 150)
        self.assertGreater(box[2], 160)

    def test_motion_roi_fallback(self) -> None:
        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(16)]
        for i in range(8, 16):
            frames[i][100:140, 200:240] = 255
        roi = compute_motion_roi(frames)
        self.assertEqual(len(roi), 4)
        self.assertGreater(roi[2] - roi[0], 50)


if __name__ == "__main__":
    unittest.main()
