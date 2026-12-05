from pathlib import Path

import pytest

from mtd.data.voc import VocObject, parse_voc

XML = """<annotation>
  <filename>000001.jpg</filename>
  <size><width>1920</width><height>1080</height><depth>3</depth></size>
  <object><name>ore carrier</name><truncated>0</truncated><difficult>0</difficult>
    <bndbox><xmin>633</xmin><ymin>467</ymin><xmax>944</xmax><ymax>510</ymax></bndbox></object>
  <object><name> Fishing Boat </name>
    <bndbox><xmin>10.5</xmin><ymin>20</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object>
</annotation>"""


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "a.xml"
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_voc_reads_image_size_and_filename(tmp_path):
    rec = parse_voc(write(tmp_path, XML))
    assert (rec.filename, rec.width, rec.height) == ("000001.jpg", 1920, 1080)


def test_parse_voc_reads_boxes_as_floats(tmp_path):
    rec = parse_voc(write(tmp_path, XML))
    assert rec.objects[0] == VocObject("ore carrier", 633.0, 467.0, 944.0, 510.0)
    assert rec.objects[1].xmin == 10.5


def test_parse_voc_normalises_class_names(tmp_path):
    rec = parse_voc(write(tmp_path, XML))
    assert rec.objects[1].name == "fishing boat"


def test_parse_voc_image_without_objects(tmp_path):
    xml = "<annotation><filename>x.jpg</filename><size><width>4</width><height>2</height></size></annotation>"
    assert parse_voc(write(tmp_path, xml)).objects == []


def test_parse_voc_missing_size_raises(tmp_path):
    with pytest.raises(ValueError, match="size"):
        parse_voc(write(tmp_path, "<annotation><filename>x.jpg</filename></annotation>"))
