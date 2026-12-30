"""Offline unit tests for the COCO converter.

These run with no Labelbox account and no network — they feed a synthetic
export record (matching Labelbox's export JSON shape) through ``convert`` and
assert the resulting COCO structure is well formed. The output is also written
to disk and loaded with ``pycocotools`` so the "loads with pycocotools" claim is
checked rather than assumed.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grasp_annot.export_coco import convert  # noqa: E402


def _point_record(point, boxes=(), width=640, height=480):
    objects = [
        {
            "name": "grasp_event",
            "bounding_box": {"top": t, "left": l, "height": h, "width": w},
        }
        for (l, t, w, h) in boxes
    ]
    objects.append({"name": "object_contact", "point": {"x": point[0], "y": point[1]}})
    return {
        "data_row": {"id": "dr_1", "global_key": "clip_a__f000010.jpg"},
        "media_attributes": {"width": width, "height": height},
        "projects": {
            "proj_1": {
                "labels": [
                    {
                        "annotations": {
                            "objects": objects,
                            "classifications": [
                                {
                                    "name": "failure_mode",
                                    "radio_answer": {"value": "drop", "name": "drop"},
                                }
                            ],
                        }
                    }
                ]
            }
        },
    }


def _fake_record():
    return _point_record((65, 120), boxes=[(50, 100, 30, 40)])


def _keypoint(coco):
    return next(a for a in coco["annotations"] if a["category_id"] == 2)


def _bbox_ann(coco):
    return next(a for a in coco["annotations"] if a["category_id"] == 1)


def test_convert_shapes():
    coco = convert([_fake_record()])

    assert {"info", "images", "annotations", "categories"} <= set(coco)
    assert len(coco["images"]) == 1
    img = coco["images"][0]
    assert img["file_name"] == "clip_a__f000010.jpg"
    assert img["width"] == 640 and img["height"] == 480
    assert img["failure_mode"] == "drop"


def test_convert_bbox_and_keypoint():
    coco = convert([_fake_record()])
    anns = coco["annotations"]
    assert len(anns) == 2

    bbox = _bbox_ann(coco)
    assert bbox["bbox"] == [50.0, 100.0, 30.0, 40.0]
    assert bbox["area"] == 30.0 * 40.0

    kp = _keypoint(coco)
    assert kp["keypoints"] == [65.0, 120.0, 2]
    assert kp["num_keypoints"] == 1


def test_keypoint_inherits_enclosing_grasp_box_for_bbox_and_area():
    """The old output had bbox [x, y, 0, 0] and area 0; that is degenerate."""
    kp = _keypoint(convert([_fake_record()]))
    assert kp["bbox"] == [50.0, 100.0, 30.0, 40.0]
    assert kp["area"] == 30.0 * 40.0
    assert kp["area"] > 0


def test_keypoint_with_no_box_gets_a_one_pixel_cell():
    kp = _keypoint(convert([_point_record((100.5, 50.5))]))
    assert kp["bbox"] == [100.5, 50.5, 1.0, 1.0]
    assert kp["area"] == 1.0


def test_keypoint_outside_the_image_is_clipped_to_a_valid_cell():
    high = _keypoint(convert([_point_record((1000, 900))]))
    assert high["bbox"] == [639.0, 479.0, 1.0, 1.0]
    low = _keypoint(convert([_point_record((-5, -5))]))
    assert low["bbox"] == [0.0, 0.0, 1.0, 1.0]


def test_keypoint_chooses_the_smallest_containing_box():
    record = _point_record((65, 120), boxes=[(0, 0, 200, 200), (60, 110, 20, 20)])
    kp = _keypoint(convert([record]))
    assert kp["bbox"] == [60.0, 110.0, 20.0, 20.0]
    assert kp["area"] == 400.0


def test_keypoint_outside_all_boxes_falls_back_to_a_cell():
    kp = _keypoint(convert([_point_record((300, 300), boxes=[(0, 0, 10, 10)])]))
    assert kp["bbox"] == [300.0, 300.0, 1.0, 1.0]
    assert kp["area"] == 1.0


def test_keypoint_box_comes_only_from_its_own_label():
    """A box in another label must not supply the keypoint's bbox."""
    record = _point_record((65, 120))
    record["projects"]["proj_1"]["labels"].append(
        {
            "annotations": {
                "objects": [
                    {
                        "name": "grasp_event",
                        "bounding_box": {"top": 100, "left": 50, "height": 40, "width": 30},
                    }
                ]
            }
        }
    )
    kp = _keypoint(convert([record]))
    assert kp["bbox"] == [65.0, 120.0, 1.0, 1.0]


def test_every_annotation_has_positive_bbox_and_area():
    coco = convert([_fake_record(), _point_record((100.5, 50.5))])
    # 2 annotations from the boxed record + 1 keypoint-only annotation.
    assert len(coco["annotations"]) == 3
    for ann in coco["annotations"]:
        assert len(ann["bbox"]) == 4
        assert ann["bbox"][2] > 0 and ann["bbox"][3] > 0
        assert ann["area"] > 0


def test_export_loads_with_pycocotools(tmp_path):
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO

    coco = convert([_fake_record()])
    path = tmp_path / "grasp_coco.json"
    path.write_text(json.dumps(coco), encoding="utf-8")

    loaded = COCO(str(path))
    assert loaded.getImgIds() == [1]
    assert sorted(loaded.getCatIds()) == [1, 2]
    assert len(loaded.loadAnns(loaded.getAnnIds())) == 2
    kp = loaded.loadAnns(loaded.getAnnIds(catIds=[2]))[0]
    assert kp["area"] == 1200.0
    assert kp["bbox"] == [50.0, 100.0, 30.0, 40.0]
    assert kp["keypoints"] == [65.0, 120.0, 2]
    assert kp["num_keypoints"] == 1


def test_convert_empty():
    coco = convert([])
    assert coco["images"] == []
    assert coco["annotations"] == []
