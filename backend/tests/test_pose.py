import numpy as np

from app.ai.detector.pose_detector import PoseDetector, PersonPose, draw_poses, KEYPOINT_NAMES


def test_missing_weights_disable_once_and_return_nothing(tmp_path):
    det = PoseDetector(str(tmp_path / "missing-pose.pt"))
    frame = np.zeros((120, 160, 3), np.uint8)
    assert det.detect(frame) == []
    assert det.detect(frame) == []
    assert not det.is_loaded
    assert "not found" in det.disabled_reason


def make_pose():
    kp = np.zeros((17, 3), np.float32)
    for i in range(17):
        kp[i] = (20 + i * 10, 30 + i * 5, 0.9)
    kp[KEYPOINT_NAMES.index("left_wrist")][2] = 0.1  # not seen
    return PersonPose([0, 0, 200, 150], 0.9, kp)


def test_point_lookup_respects_confidence():
    pose = make_pose()
    assert pose.point("nose") is not None
    assert pose.point("left_wrist") is None


def test_draw_poses_changes_image():
    img = np.zeros((200, 260, 3), np.uint8)
    draw_poses(img, [make_pose()])
    assert img.any()
