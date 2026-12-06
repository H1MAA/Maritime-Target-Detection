import pytest

from mtd.data.osd import fill_by_neighbours, parse_camera, parse_date, parse_time

# Strings below are real RapidOCR outputs on SeaShips overlays.


@pytest.mark.parametrize(("raw", "expected"), [
    ("2017-08-22星期二13：35：03", "13:35:03"),
    ("2017-08-19|星期六|16:00:10", "16:00:10"),
    ("2017-10-12星其016：16：15", "16:16:15"),   # weekday glyph read as a leading digit
    ("2017-01-05星其010：27：57", "10:27:57"),
    ("2017-08-19.星其06:49:35", "06:49:35"),
    ("2017-10-12星其四|16 : 16: 15", "16:16:15"),
    ("2017年08|月05|星期六|7：00：47", "07:00:47"),
    ("2017年08月5日星期期六97：：47", None),        # garbled -> unknown, never a wrong guess
    ("2017-08-19-星期日", None),
    ("", None),
])
def test_parse_time(raw, expected):
    assert parse_time(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("2017-08-22星期二13：35：03", "2017-08-22"),
    ("2017-08-19.星期六|06:49:35", "2017-08-19"),
    ("2017年08月5日星期期六97：：47", "2017-08-05"),
    ("2017年08|月05|星期六|7：00：47", "2017-08-05"),
    ("2017-01-04|星期三|11:19:40", "2017-01-04"),
    ("2017-13-45", None),
    ("星期三", None),
])
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("北山咀东HQ211球机", "211"),
    ("北山咀东HQZ11球机", "211"),   # Z misread for 2
    ("北山咀东H211球机", "211"),
    ("HQ104横琴码头全景摄像机", "104"),
    ("HJ104横琴码头全景摄像机", "104"),
    ("琴海北路北侧HQ011球机", "011"),
    ("琴海北HQ002球机", "002"),
    ("琴海北路北侧HJ005球机", "005"),
    ("P0821T010|琴|海北路北侧HJ05球机", "005"),  # pan/tilt readout before the name
    ("琴海北路北侧HQQ06球机", "006"),            # doubled Q
    ("琴海北路北侧HJQ05球机", "005"),
    ("琴海北路北侧HJQO5球机", "005"),            # O misread for 0
    ("琴海北路北侧HQ6球机", "006"),              # dropped zeros
    ("琴海北路北HQ7球机", "007"),
    ("琴上路北HQ0球机", None),                   # no non-zero digit -> unknown
    ("琴海北器北HQ?球机", None),
    ("琴海北路", None),
    ("", None),
])
def test_parse_camera(raw, expected):
    assert parse_camera(raw) == expected


def test_fill_by_neighbours_fills_gaps_and_outliers_with_local_majority():
    vals = ["211", "211", None, "211", "011", "211", "211", "104", "104", "104"]
    assert fill_by_neighbours(vals, radius=2) == \
        ["211", "211", "211", "211", "211", "211", "211", "104", "104", "104"]


def test_fill_by_neighbours_keeps_value_without_majority():
    assert fill_by_neighbours(["a", "b"], radius=1) == ["a", "b"]
