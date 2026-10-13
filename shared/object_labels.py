"""Canonical object labels shared by routing, API validation, and detectors."""

from __future__ import annotations

import re
from typing import Dict, Tuple


OBJECT_TYPE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "vehicle": (
        "vehicle", "vehicles", "car", "cars", "truck", "trucks",
        "bus", "buses", "small vehicle", "large vehicle",
        "车辆", "汽车", "卡车", "车",
    ),
    "ship": (
        "ship", "ships", "vessel", "vessels", "boat", "boats",
        "船", "船舶", "舰船",
    ),
    "airplane": (
        "airplane", "airplanes", "aircraft", "plane", "planes",
        "飞机", "飞行器",
    ),
    "building": (
        "building", "buildings", "house", "houses",
        "建筑", "建筑物", "房屋", "楼房",
    ),
    "tennis-court": ("tennis court", "tennis courts", "网球场"),
    "harbor": (
        "harbor", "harbors", "harbour", "harbours", "port", "ports",
        "港口", "港湾", "码头",
    ),
    "bridge": ("bridge", "bridges", "桥", "桥梁"),
    "storage-tank": (
        "storage tank", "storage tanks", "oil tank", "oil tanks",
        "油罐", "储罐",
    ),
    "baseball-diamond": (
        "baseball diamond", "baseball diamonds", "棒球场",
    ),
    "windmill": ("windmill", "windmills", "风车"),
    "ground-track-field": (
        "ground track field", "ground track fields", "田径场",
    ),
    "overpass": ("overpass", "overpasses", "立交桥"),
    "basketball-court": (
        "basketball court", "basketball courts", "篮球场",
    ),
    "swimming-pool": (
        "swimming pool", "swimming pools", "游泳池",
    ),
    "stadium": ("stadium", "stadiums", "体育场"),
    "expressway-service-area": (
        "expressway service area", "expressway service areas", "高速服务区",
    ),
    "trainstation": (
        "train station", "train stations", "railway station",
        "火车站", "铁路站",
    ),
    "roundabout": ("roundabout", "roundabouts", "环岛"),
    "airport": ("airport", "airports", "机场"),
    "expressway-toll-station": (
        "expressway toll station", "toll station", "收费站",
    ),
    "chimney": ("chimney", "chimneys", "烟囱"),
    "soccer-ball-field": (
        "soccer field", "soccer fields", "football field", "足球场",
    ),
    "dam": ("dam", "dams", "水坝"),
    "golffield": ("golf field", "golf course", "高尔夫球场"),
    "helicopter": ("helicopter", "helicopters", "直升机"),
    "container-crane": (
        "container crane", "container cranes", "集装箱起重机", "岸桥",
    ),
    "helipad": ("helipad", "helipads", "直升机坪"),
}


def _normalized_key(value: str) -> str:
    normalized = re.sub(r"[\s_]+", "-", value.strip().lower())
    return normalized.strip("-")


_ALIAS_TO_CANONICAL = {
    _normalized_key(alias): canonical
    for canonical, aliases in OBJECT_TYPE_ALIASES.items()
    for alias in (canonical, *aliases)
}


def normalize_object_type(value: str) -> str:
    """Map known Chinese or English labels to one detector-facing label."""
    normalized = _normalized_key(value)
    return _ALIAS_TO_CANONICAL.get(normalized, normalized)


def extract_object_type(query: str, default: str = "object") -> str:
    """Extract one canonical object type from a Chinese or English query."""
    query_lower = query.lower()
    candidates = sorted(
        (
            (alias, canonical)
            for canonical, aliases in OBJECT_TYPE_ALIASES.items()
            for alias in aliases
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for alias, canonical in candidates:
        if alias.isascii():
            if re.search(
                rf"(?<![a-z0-9]){re.escape(alias.lower())}(?![a-z0-9])",
                query_lower,
            ):
                return canonical
        elif alias in query:
            return canonical
    return default
