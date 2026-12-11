"""Configurable Jitsi Meet External API integration for two-way video consultation."""

from __future__ import annotations

import html
import re
from typing import Optional

import streamlit.components.v1 as components

DEFAULT_JITSI_DOMAIN = "meet.jit.si"


def sanitize_room_id(room_id: str) -> str:
    """Restrict room ID to safe alphanumeric/dash/underscore characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", str(room_id or "").strip())
    return cleaned.strip("-") or "pulse-telemed-room"


def sanitize_domain(domain: str) -> str:
    """Normalize external Jitsi domain (host[:port] only, no scheme/path)."""
    raw = str(domain or DEFAULT_JITSI_DOMAIN).strip()
    raw = re.sub(r"^https?://", "", raw, flags=re.IGNORECASE)
    raw = raw.split("/")[0].strip()
    if not raw or not re.match(r"^[a-zA-Z0-9.-]+(:\d+)?$", raw):
        return DEFAULT_JITSI_DOMAIN
    return raw


def build_jitsi_embed_html(
    *,
    room_id: str,
    display_name: str,
    domain: str = DEFAULT_JITSI_DOMAIN,
    start_with_audio_muted: bool = False,
    start_with_video_muted: bool = False,
    height_px: int = 440,
    retry_token: int = 0,
) -> str:
    """Build standalone HTML using Jitsi External API with explicit truthful status & retry."""
    safe_room = sanitize_room_id(room_id)
    safe_domain = sanitize_domain(domain)
    safe_name = html.escape(display_name or "Participant", quote=True)
    audio_muted_js = "true" if start_with_audio_muted else "false"
    video_muted_js = "true" if start_with_video_muted else "false"
    room_url = f"https://{safe_domain}/{safe_room}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ background: #0B1220; color: #E2E8F0; }}
  .jitsi-shell {{
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    overflow: hidden;
    background: #0F172A;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
  }}
  .jitsi-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 14px;
    background: #111827;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    font-size: 12px;
  }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.15);
    color: #FCD34D;
    border: 1px solid rgba(245, 158, 11, 0.35);
  }}
  .status-pill.connected {{
    background: rgba(16, 185, 129, 0.16);
    color: #6EE7B7;
    border-color: rgba(16, 185, 129, 0.4);
  }}
  .status-pill.error {{
    background: rgba(239, 68, 68, 0.16);
    color: #FCA5A5;
    border-color: rgba(239, 68, 68, 0.4);
  }}
  .bar-actions {{ display: flex; align-items: center; gap: 8px; }}
  .btn-mini {{
    background: #1E293B;
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 11px;
    cursor: pointer;
    text-decoration: none;
  }}
  .btn-mini:hover {{ background: #334155; }}
  #jitsi-mount {{ width: 100%; height: {max(280, int(height_px) - 42)}px; position: relative; background: #090D16; }}
  #jitsi-fallback {{
    display: none;
    padding: 28px 20px;
    text-align: center;
    color: #CBD5E1;
    height: 100%;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    gap: 12px;
  }}
</style>
</head>
<body>
<div class="jitsi-shell" data-retry="{int(retry_token)}">
  <div class="jitsi-bar">
    <div>
      <span id="call-status" class="status-pill">Connecting to {html.escape(safe_domain)}...</span>
      <span style="margin-left:8px;color:#94A3B8;">Room: <code style="color:#F8FAFC;">{html.escape(safe_room)}</code></span>
    </div>
    <div class="bar-actions">
      <button id="retry-btn" class="btn-mini" type="button">Retry Call</button>
      <a class="btn-mini" href="{html.escape(room_url, quote=True)}" target="_blank" rel="noopener">Open in New Tab</a>
    </div>
  </div>
  <div id="jitsi-mount">
    <div id="jitsi-fallback">
      <div style="font-size:15px;font-weight:700;color:#FCA5A5;">Unable to connect to video meeting provider ({html.escape(safe_domain)})</div>
      <div id="jitsi-err-detail" style="font-size:12.5px;max-width:460px;line-height:1.5;color:#94A3B8;">
        Check internet access, browser camera/microphone permissions, or corporate firewall rules. Local rPPG vital screening continues independently.
      </div>
      <button id="fallback-retry-btn" class="btn-mini" type="button" style="padding:7px 14px;background:#DC2626;border-color:#EF4444;color:#fff;font-weight:600;">
        Retry Connection
      </button>
    </div>
  </div>
</div>
<script>
(function() {{
  const statusEl = document.getElementById("call-status");
  const mountEl = document.getElementById("jitsi-mount");
  const fallbackEl = document.getElementById("jitsi-fallback");
  const detailEl = document.getElementById("jitsi-err-detail");
  let api = null;
  let joined = false;

  function setStatus(text, cls) {{
    statusEl.textContent = text;
    statusEl.className = "status-pill" + (cls ? " " + cls : "");
  }}

  function showError(msg) {{
    setStatus("Not Connected (Error)", "error");
    if (msg) detailEl.textContent = msg;
    fallbackEl.style.display = "flex";
  }}

  function startJitsi() {{
    joined = false;
    fallbackEl.style.display = "none";
    setStatus("Connecting to {html.escape(safe_domain)}...", "");
    if (api) {{
      try {{ api.dispose(); }} catch (_) {{}}
      api = null;
    }}
    if (typeof window.JitsiMeetExternalAPI !== "function") {{
      showError("Jitsi External API script did not load from {html.escape(safe_domain)}. Click Retry or open the room in a new tab.");
      return;
    }}
    try {{
      api = new window.JitsiMeetExternalAPI("{safe_domain}", {{
        roomName: "{safe_room}",
        parentNode: mountEl,
        width: "100%",
        height: "100%",
        userInfo: {{ displayName: "{safe_name}" }},
        configOverwrite: {{
          prejoinPageEnabled: true,
          startWithAudioMuted: {audio_muted_js},
          startWithVideoMuted: {video_muted_js},
          disableDeepLinking: true,
        }},
        interfaceConfigOverwrite: {{
          TOOLBAR_BUTTONS: ["microphone", "camera", "hangup", "tileview", "settings", "fullscreen"],
          SHOW_JITSI_WATERMARK: false,
        }},
      }});
      api.addListener("videoConferenceJoined", () => {{
        joined = true;
        setStatus("Connected (Two-Way Call Active)", "connected");
      }});
      api.addListener("videoConferenceLeft", () => {{
        setStatus("Call Ended", "");
      }});
      api.addListener("readyToClose", () => {{
        setStatus("Disconnected / Closed", "");
      }});
      api.addListener("cameraError", (err) => {{
        setStatus("Camera Permission / Device Error", "error");
        if (!joined) showError("Browser camera permission denied or camera busy with another app (e.g., local rPPG OpenCV capture).");
      }});
      api.addListener("micError", () => {{
        setStatus("Microphone Permission Error", "error");
      }});
      setTimeout(() => {{
        if (!joined && api) {{
          setStatus("Waiting in Lobby / Pre-Join", "");
        }}
      }}, 4500);
    }} catch (err) {{
      showError("Failed to initialize Jitsi session: " + (err && err.message ? err.message : String(err)));
    }}
  }}

  function loadAndBoot() {{
    if (typeof window.JitsiMeetExternalAPI === "function") {{
      startJitsi();
      return;
    }}
    const existing = document.getElementById("jitsi-ext-script");
    if (existing) existing.remove();
    const s = document.createElement("script");
    s.id = "jitsi-ext-script";
    s.src = "https://{safe_domain}/external_api.js";
    s.async = true;
    s.onload = startJitsi;
    s.onerror = () => showError("Could not reach https://{safe_domain}/external_api.js. Offline or blocked by network.");
    document.head.appendChild(s);
  }}

  document.getElementById("retry-btn").addEventListener("click", loadAndBoot);
  document.getElementById("fallback-retry-btn").addEventListener("click", loadAndBoot);
  loadAndBoot();
}})();
</script>
</body>
</html>"""


def render_jitsi_consultation_embed(
    *,
    room_id: str,
    display_name: str,
    domain: str = DEFAULT_JITSI_DOMAIN,
    start_with_audio_muted: bool = False,
    start_with_video_muted: bool = False,
    height_px: int = 440,
    retry_token: int = 0,
) -> None:
    """Render the configurable Jitsi External API component inside Streamlit."""
    markup = build_jitsi_embed_html(
        room_id=room_id,
        display_name=display_name,
        domain=domain,
        start_with_audio_muted=start_with_audio_muted,
        start_with_video_muted=start_with_video_muted,
        height_px=height_px,
        retry_token=retry_token,
    )
    components.html(markup, height=height_px + 6, scrolling=False)
