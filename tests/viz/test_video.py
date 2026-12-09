import numpy as np

from mtd.viz.video import (
    draw_frame,
    ffmpeg_cmd,
    natural_sorted,
    tracker_config,
)


def test_natural_sorted_orders_frame_numbers_numerically():
    names = ["seq/frame10L.jpg", "seq/frame9L.jpg", "seq/frame100L.jpg", "seq/frame1L.jpg"]
    assert natural_sorted(names) == ["seq/frame1L.jpg", "seq/frame9L.jpg", "seq/frame10L.jpg",
                                     "seq/frame100L.jpg"]


def test_draw_frame_draws_boxes_and_puts_the_banner_in_a_strip_above_the_image():
    img = np.zeros((200, 300, 3), np.uint8)
    out = draw_frame(img, np.array([[50, 60, 150, 120]], float), np.array([0.8]),
                     ids=np.array([7]), banner="p00 thr 0.19")
    assert img.sum() == 0                                  # input untouched
    strip = out.shape[0] - img.shape[0]
    assert strip > 0 and out.shape[1:] == img.shape[1:] and out.dtype == np.uint8
    assert out[:strip].any()                               # banner text in the strip
    body = out[strip:]
    assert body[60, 100].any() and body[120, 100].any()    # top and bottom edges, not covered
    assert not body[90, 100].any()                         # box interior left clear
    assert draw_frame(img, np.zeros((0, 4)), np.zeros(0)).shape == img.shape   # no banner, no strip


def test_draw_frame_with_gt_and_no_detections():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw_frame(img, np.zeros((0, 4)), np.zeros(0), gt=np.array([[10, 10, 40, 40]], float))
    assert out[10, 25].any()


def test_ffmpeg_cmd_writes_browser_playable_h264_from_bgr_frames():
    cmd = ffmpeg_cmd("out.mp4", 1278, 958, 10)
    assert cmd[0] == "ffmpeg" and cmd[-1] == "out.mp4"
    assert "1278x958" in cmd and "bgr24" in cmd and "libx264" in cmd and "yuv420p" in cmd
    # yuv420p needs even sizes: odd inputs are padded
    assert any("pad=" in c for c in ffmpeg_cmd("o.mp4", 1279, 957, 10))


def test_tracker_config_aligns_bytetrack_with_the_operating_threshold():
    cfg = tracker_config(0.19)
    assert cfg["tracker_type"] == "bytetrack"
    assert cfg["track_high_thresh"] == cfg["new_track_thresh"] == 0.19
    assert cfg["track_low_thresh"] < 0.19


def test_output_size_caps_width_keeps_aspect_and_even_sizes():
    from mtd.viz.video import output_size

    assert output_size(3840, 2160, 1920) == (1920, 1080)
    assert output_size(1278, 958, 1920) == (1278, 958)       # never upscales
    assert output_size(1278, 958, None) == (1278, 958)
    w, h = output_size(4000, 3001, 1279)
    assert w % 2 == 0 and h % 2 == 0 and abs(w / h - 4000 / 3001) < 0.01
