"""
utils/bin_router.py
Maps a detected material class to the correct bin.
Reads rules from configs/bin_routing.yaml so you can customise
without touching code.
"""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import yaml

SUPERCLASS_MAP = {
    "plastic": list(range(0, 6)),
    "glass": list(range(6, 9)),
    "metal": list(range(9, 13)),
    "paper": list(range(13, 17)),
    "organic": list(range(17, 21)),
    "ewaste": list(range(21, 25)),
    "general": list(range(25, 30)),
}

CLASS_TO_SUPER: dict[int, str] = {}
for sup, ids in SUPERCLASS_MAP.items():
    for cid in ids:
        CLASS_TO_SUPER[cid] = sup


@dataclass
class BinResult:
    class_id: int
    class_name: str
    superclass: str
    bin_key: str
    bin_label: str
    bin_color: tuple  # BGR
    confidence: float
    bbox: tuple = ()  # (x1, y1, x2, y2) — filled by detect.py


class BinRouter:
    def __init__(self, config_path: str = "configs/bin_routing.yaml"):
        cfg_file = Path(config_path)
        if not cfg_file.exists():
            raise FileNotFoundError(f"Bin routing config not found: {cfg_file}")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.bins: dict[str, dict] = cfg["bins"]
        self.conf_threshold: float = cfg.get("confidence_threshold", 0.50)

        self._mat_to_bin: dict[str, str] = {}
        for bin_key, info in self.bins.items():
            for mat in info.get("materials", []):
                self._mat_to_bin[mat.lower()] = bin_key

    def route(
        self, class_id: int, class_name: str, confidence: float
    ) -> BinResult | None:
        if confidence < self.conf_threshold:
            return None
        superclass = CLASS_TO_SUPER.get(class_id, "general")
        bin_key = self._resolve_bin(class_name, superclass)
        bin_info = self.bins[bin_key]
        return BinResult(
            class_id=class_id,
            class_name=class_name,
            superclass=superclass,
            bin_key=bin_key,
            bin_label=bin_info["label"],
            bin_color=tuple(bin_info["color"]),
            confidence=confidence,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _resolve_bin(self, class_name: str, superclass: str) -> str:
        name = class_name.lower().replace(" ", "_")
        if name in self._mat_to_bin:
            return self._mat_to_bin[name]
        if superclass in self._mat_to_bin:
            return self._mat_to_bin[superclass]
        return "general"
