"""Custom Streamlit Three.js component wrapper for the 3D anatomical heart and vessels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

_component_func = components.declare_component(
    "pulse_3d_experience",
    path=str(_FRONTEND_DIR),
)


def frontend_assets_status() -> dict[str, bool]:
    """Verify presence of bundled 3D frontend files and uploaded reference images."""
    return {
        "index_html": (_FRONTEND_DIR / "index.html").is_file(),
        "hero_js": (_FRONTEND_DIR / "hero.js").is_file(),
        "styles_css": (_FRONTEND_DIR / "styles.css").is_file(),
        "heart_glb": (_FRONTEND_DIR / "assets" / "heart.glb").is_file(),
        "heart_ref_jpg": (_FRONTEND_DIR / "assets" / "heart_ref.jpg").is_file(),
        "vessel_ref_jpg": (_FRONTEND_DIR / "assets" / "vessel_ref.jpg").is_file(),
    }


def render_pulse_3d_hero(
    *,
    bpm: float = 60.0,
    camera_active: bool = False,
    confidence: float = 0.0,
    height: int = 720,
    key: str = "pulse_hero_3d",
) -> Optional[Any]:
    """Render the continuous 3D Three.js anatomical heart landing hero."""
    return _component_func(
        bpm=float(bpm),
        camera_active=bool(camera_active),
        confidence=float(confidence),
        height=int(height),
        key=key,
        default=None,
    )
