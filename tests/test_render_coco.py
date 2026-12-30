"""The demo's COCO record must not contain a zero-area keypoint annotation."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import render_grasp_sim as R  # noqa: E402


def test_write_coco_keypoint_inherits_grasp_box(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "EXPORTS_DIR", tmp_path)
    fig, ax = plt.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    try:
        out = R.write_coco(ax, (3.0, 3.0), (2.0, 2.0, 4.0, 3.0))
    finally:
        plt.close(fig)

    coco = json.loads(out.read_text(encoding="utf-8"))
    assert len(coco["annotations"]) == 2
    box = next(a for a in coco["annotations"] if a["category_id"] == 1)
    kp = next(a for a in coco["annotations"] if a["category_id"] == 2)
    assert box["area"] > 0 and box["bbox"][2] > 0 and box["bbox"][3] > 0
    assert kp["bbox"] == box["bbox"]
    assert kp["area"] == box["area"] > 0
    assert kp["keypoints"][2] == 2
    assert kp["num_keypoints"] == 1
