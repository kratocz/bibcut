import numpy as np
import pytest

from bibcut.textbox import det_input, regions, text_boxes


def test_regions_are_4_connected_with_mean_probability():
    prob = np.zeros((6, 8), dtype=np.float32)
    prob[1:3, 1:4] = 0.8  # one block
    prob[3, 4] = 0.9  # touches the block only diagonally: its own region
    prob[4:6, 6:8] = 0.5
    prob[4, 7] = 0.7
    got = regions(prob, 0.3)
    assert [box for box, _ in got] == [(1, 3, 1, 4), (3, 4, 4, 5), (4, 6, 6, 8)]
    assert [round(m, 4) for _, m in got] == [0.8, 0.9, 0.55]


def test_regions_join_a_u_shape_that_meets_only_at_the_bottom():
    prob = np.zeros((4, 5), dtype=np.float32)
    prob[0:3, 0] = 1.0
    prob[0:3, 4] = 1.0
    prob[3, :] = 1.0
    assert [box for box, _ in regions(prob, 0.3)] == [(0, 4, 0, 5)]


def test_regions_of_an_empty_map():
    assert regions(np.zeros((5, 5), dtype=np.float32), 0.3) == []


def test_text_boxes_unclip_scale_and_filter():
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[10:20, 8:48] = 0.9  # kept: 40 x 10, grows by 40*10*1.5/(2*50) = 6
    prob[30:40, 8:48] = 0.4  # region above 0.3 but mean below 0.6: dropped
    prob[50:52, 8:48] = 0.9  # 2 rows tall: dropped
    # Crop twice the map's size in both directions.
    assert text_boxes(prob, (128, 128), 0.3, 0.6, 1.5) == [(4, 8, 108, 52)]


def test_text_boxes_clip_to_the_crop():
    prob = np.zeros((32, 32), dtype=np.float32)
    prob[0:10, 0:32] = 0.9
    (x0, y0, x1, y1) = text_boxes(prob, (32, 32), 0.3, 0.6, 1.5)[0]
    assert (x0, y0) == (0, 0) and (x1, y1) == (32, 15)


@pytest.mark.parametrize(("h", "w", "shape"), [(100, 60, (640, 384)), (20, 300, (32, 640))])
def test_det_input_scales_the_long_side_to_multiples_of_32(h, w, shape):
    crop = np.full((h, w, 3), 128, dtype=np.uint8)
    x = det_input(crop, 640)
    assert x.shape == (1, 3, *shape) and x.dtype == np.float32
    # BGR order: the first channel is normalized with the first ImageNet statistic.
    assert np.allclose(x[0, 0], (128 / 255 - 0.485) / 0.229, atol=1e-5)
