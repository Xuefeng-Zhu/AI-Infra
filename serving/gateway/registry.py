"""Model registry: maps public model names (e.g. 'qwen-0.5b-q4') to backend ids.

A registry entry also carries routing metadata: default max_tokens, tier
(free/pro/enterprise), and any model-specific knobs.

For this demo we register the Qwen2.5-0.5B GGUFs that inferbench already
produced. In real prod, the registry would be loaded from a config service
and updated without restart.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelEntry:
    id: str                    # public model name (e.g. "qwen-0.5b-q4")
    backend_id: str            # internal backend id
    model_path: str            # absolute path to GGUF
    tier: str = "free"         # free | pro | enterprise
    default_max_tokens: int = 128
    n_ctx: int = 2048
    description: str = ""


@dataclass
class ModelRegistry:
    _models: dict[str, ModelEntry] = field(default_factory=dict)

    def add(self, entry: ModelEntry) -> None:
        if entry.id in self._models:
            raise ValueError(f"duplicate model id: {entry.id}")
        self._models[entry.id] = entry

    def resolve(self, model_name: str) -> ModelEntry | None:
        return self._models.get(model_name)

    def list_models(self) -> list[ModelEntry]:
        return list(self._models.values())

    def model_names(self) -> list[str]:
        return list(self._models.keys())

    @classmethod
    def default(cls) -> "ModelRegistry":
        """Default registry: register whatever Qwen GGUFs exist under
        ../inferbench/models/. If none exist, returns an empty registry
        (gateway will report 0 loaded backends, which is fine for unit
        tests that don't need real inference)."""
        reg = cls()
        # Try to discover GGUFs relative to this serving/ directory
        here = Path(__file__).resolve().parent.parent.parent
        models_dir = here / "inferbench" / "models"
        if not models_dir.exists():
            return reg
        for gguf in sorted(models_dir.glob("*.gguf")):
            stem = gguf.stem
            # Derive a tier from quant label (Q4 -> free, Q5 -> pro, Q8 -> enterprise)
            quant = stem.rsplit("-", 1)[-1] if "-" in stem else ""
            tier = {"Q4_K_M": "free", "Q5_K_M": "pro"}.get(quant, "enterprise")
            entry_id = f"qwen-0.5b-{quant.lower()}"
            backend_id = f"backend-{quant.lower()}"
            reg.add(ModelEntry(
                id=entry_id,
                backend_id=backend_id,
                model_path=str(gguf.resolve()),
                tier=tier,
                default_max_tokens=128 if tier == "free" else 256,
                description=f"Qwen2.5-0.5B-Instruct at {quant}",
            ))
        return reg

    @classmethod
    def from_yaml(cls, path: str) -> "ModelRegistry":
        """Optional YAML loader. Kept simple — no PyYAML dep, parse by hand."""
        import re
        reg = cls()
        current: dict[str, Any] = {}
        with open(path) as f:
            for raw in f:
                line = raw.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                if line.startswith("- "):
                    if current:
                        reg.add(ModelEntry(**current))
                    current = {"id": line[2:].strip()}
                    continue
                m = re.match(r"^\s+([a-z_]+):\s*(.*)$", line)
                if m:
                    key, val = m.group(1), m.group(2).strip()
                    if key in ("default_max_tokens", "n_ctx"):
                        val = int(val)
                    current[key] = val
            if current:
                reg.add(ModelEntry(**current))
        return reg