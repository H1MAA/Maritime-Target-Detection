"""Pascal VOC XML annotation parsing."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class VocObject:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class VocRecord:
    filename: str
    width: int
    height: int
    objects: list[VocObject] = field(default_factory=list)


def parse_voc(path: str | Path) -> VocRecord:
    """Parse one VOC XML file. Class names are stripped and lower-cased."""
    root = ET.parse(path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{path}: missing <size>")
    objects = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        objects.append(
            VocObject(
                obj.findtext("name", "").strip().lower(),
                *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")),
            )
        )
    return VocRecord(
        filename=root.findtext("filename", "").strip(),
        width=int(size.findtext("width")),
        height=int(size.findtext("height")),
        objects=objects,
    )
