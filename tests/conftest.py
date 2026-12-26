import numpy as np
import pytest


@pytest.fixture
def video(tmp_path):
    import cv2
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 24))
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    for i in range(10):
        writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
    writer.release()
    return path
