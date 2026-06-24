"""
Fast BVH stick-figure viewer for the Gradio demo.

The UI path is intentionally direct:

    BVH -> world-space joint positions JSON -> iframe srcdoc

No MP4/PNG rendering, no generated HTML files, and no Gradio /file route.
"""
from __future__ import annotations

import html
import json
import os
from typing import Any

import numpy as np


GRADIO_DIR = os.path.dirname(os.path.abspath(__file__))
THREE_MODULE_PATH = os.path.join(GRADIO_DIR, "static", "three", "three.module.js")
_THREE_SOURCE: str | None = None


def _load_three_source() -> str:
    """Load Three.js once and inline it into the iframe module."""
    global _THREE_SOURCE
    if _THREE_SOURCE is None:
        with open(THREE_MODULE_PATH, "r", encoding="utf-8") as f:
            source = f.read()
        _THREE_SOURCE = source.replace("</script", "<\\/script")
    return _THREE_SOURCE


def _load_bvh_motion(bvh_path: str) -> tuple[np.ndarray, list[dict[str, Any]], float]:
    """Load BVH and return world-space positions, joint metadata, and fps."""
    from fairmotion.data import bvh as bvh_loader

    motion = bvh_loader.load(bvh_path)
    if motion.num_frames() == 0:
        raise ValueError(f"BVH has no frames: {bvh_path}")

    positions = motion.to_matrix(local=False)[..., :3, 3].astype(np.float32)
    joints = motion.skel.joints
    name_to_idx = {joint.name: idx for idx, joint in enumerate(joints)}

    joint_data: list[dict[str, Any]] = []
    for joint in joints:
        parent = -1
        if joint.parent_joint is not None:
            parent = name_to_idx.get(joint.parent_joint.name, -1)
        joint_data.append({"name": joint.name, "parent": parent})

    return positions, joint_data, float(motion.fps or 20)


def bvh_to_stick_json(
    bvh_path: str,
    *,
    max_frames: int = 300,
    frame_stride: int = 1,
    scale: float = 0.01,
    precision: int = 5,
) -> dict[str, Any]:
    """Convert a BVH file to the JSON contract consumed by the viewer."""
    if not bvh_path or not os.path.exists(bvh_path):
        raise FileNotFoundError(f"BVH file does not exist: {bvh_path}")
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")

    positions, joints, fps = _load_bvh_motion(bvh_path)
    positions = positions[::frame_stride]
    if max_frames > 0:
        positions = positions[:max_frames]
    positions = positions * scale
    if precision >= 0:
        positions = np.round(positions, precision)

    return {
        "fps": max(1, round(fps / frame_stride)),
        "joints": joints,
        "frames": positions.tolist(),
    }


def _viewer_document(motion_data: dict[str, Any], title: str = "") -> str:
    three_source = _load_three_source()
    motion_json = json.dumps(motion_data, ensure_ascii=False, separators=(",", ":"))
    motion_json = motion_json.replace("</", "<\\/")
    title_json = json.dumps(title or "", ensure_ascii=False)

    viewer_js = f"""
const motionData = JSON.parse(document.getElementById('motion-data').textContent);
const title = {title_json};
document.getElementById('title').textContent = title;

const container = document.getElementById('scene');
const playPauseButton = document.getElementById('playPause');
const timeline = document.getElementById('timeline');
const frameLabel = document.getElementById('frameLabel');

if (!motionData.frames || motionData.frames.length === 0) {{
  document.body.insertAdjacentHTML('beforeend', '<div class="message">No motion data</div>');
  throw new Error('No motion data');
}}

timeline.max = String(motionData.frames.length - 1);

const scene = new Scene();
scene.background = new Color(0x161616);

const camera = new PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.001, 100000);
const renderer = new WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = SRGBColorSpace;
renderer.shadowMap.enabled = true;
container.appendChild(renderer.domElement);

scene.add(new HemisphereLight(0xffffff, 0x303030, 2.1));
const keyLight = new DirectionalLight(0xffffff, 2.2);
keyLight.position.set(4, 7, 5);
keyLight.castShadow = true;
scene.add(keyLight);

function calculateBounds(frames) {{
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  for (const frame of frames) {{
    for (const p of frame) {{
      min.min(new Vector3(p[0], p[1], p[2]));
      max.max(new Vector3(p[0], p[1], p[2]));
    }}
  }}
  if (!Number.isFinite(min.x)) {{
    min.set(-1, 0, -1);
    max.set(1, 2, 1);
  }}
  const size = new Vector3().subVectors(max, min);
  const center = new Vector3().addVectors(min, max).multiplyScalar(0.5);
  return {{ min, max, size, center, maxRange: Math.max(size.x, size.y, size.z, 0.001) }};
}}

function calculateFrameBounds(frame) {{
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  for (const p of frame) {{
    min.min(new Vector3(p[0], p[1], p[2]));
    max.max(new Vector3(p[0], p[1], p[2]));
  }}
  if (!Number.isFinite(min.x)) {{
    min.set(-1, 0, -1);
    max.set(1, 2, 1);
  }}
  const size = new Vector3().subVectors(max, min);
  const center = new Vector3().addVectors(min, max).multiplyScalar(0.5);
  return {{ min, max, size, center, maxRange: Math.max(size.x, size.y, size.z, 0.001) }};
}}

function median(values) {{
  if (!values.length) return 1;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}}

const bounds = calculateBounds(motionData.frames);
const frameBounds = motionData.frames.map(calculateFrameBounds);
const bodyRange = Math.max(median(frameBounds.map((frame) => frame.maxRange)), 0.001);
const floorSize = Math.max(bounds.maxRange * 1.6, bodyRange * 2.6, 1);
const floor = new Mesh(
  new PlaneGeometry(floorSize, floorSize),
  new MeshStandardMaterial({{ color: 0x242424, roughness: 0.86 }})
);
floor.rotation.x = -Math.PI / 2;
floor.position.set(bounds.center.x, bounds.min.y - bounds.maxRange * 0.015, bounds.center.z);
floor.receiveShadow = true;
scene.add(floor);

const grid = new GridHelper(floorSize, 20, 0x464646, 0x303030);
grid.position.copy(floor.position);
scene.add(grid);

const target = frameBounds[0].center.clone();
let yaw = Math.PI / 4;
let pitch = 0.42;
let distance = Math.max(bodyRange * 2.0, 1);

function clamp(value, min, max) {{
  return Math.min(Math.max(value, min), max);
}}

function updateCamera() {{
  const cp = Math.cos(pitch);
  camera.position.set(
    target.x + distance * cp * Math.sin(yaw),
    target.y + distance * Math.sin(pitch),
    target.z + distance * cp * Math.cos(yaw)
  );
  camera.near = Math.max(bodyRange / 1000, 0.001);
  camera.far = Math.max(bounds.maxRange * 30, bodyRange * 30, 100);
  camera.lookAt(target);
  camera.updateProjectionMatrix();
}}
updateCamera();

let dragging = false;
let lastX = 0;
let lastY = 0;
renderer.domElement.addEventListener('pointerdown', (event) => {{
  dragging = true;
  lastX = event.clientX;
  lastY = event.clientY;
  renderer.domElement.setPointerCapture(event.pointerId);
}});
renderer.domElement.addEventListener('pointermove', (event) => {{
  if (!dragging) return;
  const dx = event.clientX - lastX;
  const dy = event.clientY - lastY;
  lastX = event.clientX;
  lastY = event.clientY;
  yaw -= dx * 0.006;
  pitch = clamp(pitch + dy * 0.006, -1.2, 1.2);
  updateCamera();
}});
renderer.domElement.addEventListener('pointerup', (event) => {{
  dragging = false;
  renderer.domElement.releasePointerCapture(event.pointerId);
}});
renderer.domElement.addEventListener('wheel', (event) => {{
  event.preventDefault();
  distance = clamp(distance * (1 + event.deltaY * 0.001), bodyRange * 0.2, bodyRange * 12);
  updateCamera();
}}, {{ passive: false }});

const jointRadius = Math.min(Math.max(bodyRange * 0.012, 0.015), bodyRange * 0.045);
const stickRadius = Math.max(jointRadius * 0.32, bodyRange * 0.004);
const jointMaterial = new MeshStandardMaterial({{ color: 0x4fb3ff, roughness: 0.38 }});
const rootMaterial = new MeshStandardMaterial({{ color: 0xff6f59, roughness: 0.38 }});
const stickMaterial = new MeshStandardMaterial({{ color: 0xf2c14e, roughness: 0.5 }});

const joints = motionData.joints.map((joint) => {{
  const sphere = new Mesh(
    new SphereGeometry(jointRadius, 20, 12),
    joint.parent < 0 ? rootMaterial : jointMaterial
  );
  sphere.name = joint.name;
  sphere.castShadow = true;
  scene.add(sphere);
  return sphere;
}});

const sticks = motionData.joints.map((joint) => {{
  if (joint.parent < 0) return null;
  const stick = new Mesh(
    new CylinderGeometry(stickRadius, stickRadius, 1, 12),
    stickMaterial
  );
  stick.castShadow = true;
  scene.add(stick);
  return stick;
}});

const start = new Vector3();
const end = new Vector3();
const midpoint = new Vector3();
const direction = new Vector3();
const yAxis = new Vector3(0, 1, 0);

function setStickBetween(stick, from, to) {{
  if (!stick) return;
  start.fromArray(from);
  end.fromArray(to);
  direction.copy(end).sub(start);
  const length = direction.length();
  if (length < 1e-8) {{
    stick.visible = false;
    return;
  }}
  stick.visible = true;
  midpoint.copy(start).add(end).multiplyScalar(0.5);
  stick.position.copy(midpoint);
  stick.scale.set(1, length, 1);
  stick.quaternion.setFromUnitVectors(yAxis, direction.normalize());
}}

let currentFrame = 0;
let isPlaying = motionData.frames.length > 1;
let lastTimestamp = 0;
let frameAccumulator = 0;

function updateFrame(frameIndex) {{
  const frame = motionData.frames[frameIndex];
  target.copy(frameBounds[frameIndex].center);
  for (let i = 0; i < joints.length; i += 1) {{
    joints[i].position.fromArray(frame[i]);
  }}
  for (let child = 0; child < motionData.joints.length; child += 1) {{
    const parent = motionData.joints[child].parent;
    if (parent >= 0) {{
      setStickBetween(sticks[child], frame[parent], frame[child]);
    }}
  }}
  timeline.value = String(frameIndex);
  frameLabel.textContent = `${{frameIndex}} / ${{motionData.frames.length - 1}}`;
  updateCamera();
}}

window.__stickViewerDebug = {{
  getJointPositions: () => joints.map(joint => joint.position.toArray()),
  getCurrentFrame: () => currentFrame,
  getFrameCount: () => motionData.frames.length
}};

function animate(timestamp) {{
  requestAnimationFrame(animate);
  if (!lastTimestamp) lastTimestamp = timestamp;
  const delta = (timestamp - lastTimestamp) / 1000;
  lastTimestamp = timestamp;

  if (isPlaying) {{
    frameAccumulator += delta * motionData.fps;
    if (frameAccumulator >= 1) {{
      currentFrame = (currentFrame + Math.floor(frameAccumulator)) % motionData.frames.length;
      frameAccumulator %= 1;
      updateFrame(currentFrame);
    }}
  }}
  renderer.render(scene, camera);
}}

playPauseButton.addEventListener('click', () => {{
  isPlaying = !isPlaying;
  playPauseButton.textContent = isPlaying ? 'II' : '>';
}});

timeline.addEventListener('input', (event) => {{
  currentFrame = Number(event.target.value);
  frameAccumulator = 0;
  updateFrame(currentFrame);
}});

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  renderer.setSize(window.innerWidth, window.innerHeight);
  updateCamera();
}});

updateFrame(currentFrame);
playPauseButton.textContent = isPlaying ? 'II' : '>';
requestAnimationFrame(animate);
"""
    viewer_js = "(() => {\n" + viewer_js + "\n})();"
    viewer_js = viewer_js.replace("</script", "<\\/script")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    html, body {{
      margin: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      font-family: Arial, Helvetica, sans-serif;
      background: #161616;
      color: #f4f4f4;
    }}
    #scene {{ position: fixed; inset: 0; }}
    .title {{
      position: fixed;
      top: 10px;
      left: 12px;
      z-index: 2;
      max-width: calc(100% - 24px);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: rgba(255, 255, 255, 0.86);
      font-size: 13px;
      pointer-events: none;
    }}
    .controls {{
      position: fixed;
      left: 50%;
      bottom: 14px;
      z-index: 2;
      display: flex;
      align-items: center;
      gap: 10px;
      width: min(520px, calc(100vw - 28px));
      padding: 10px 12px;
      transform: translateX(-50%);
      border: 1px solid rgba(255, 255, 255, 0.14);
      border-radius: 8px;
      background: rgba(0, 0, 0, 0.58);
      backdrop-filter: blur(10px);
      box-sizing: border-box;
    }}
    button {{
      flex: 0 0 auto;
      width: 38px;
      height: 32px;
      border: 0;
      border-radius: 6px;
      background: #f2c14e;
      color: #161616;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
    }}
    input[type="range"] {{
      flex: 1 1 auto;
      min-width: 0;
      accent-color: #f2c14e;
    }}
    .frame-label {{
      flex: 0 0 auto;
      min-width: 74px;
      color: #dddddd;
      font-size: 12px;
      text-align: right;
    }}
    .message {{
      position: fixed;
      inset: 0;
      display: grid;
      place-items: center;
      color: rgba(255, 255, 255, 0.8);
      font-size: 14px;
    }}
  </style>
</head>
<body>
  <div id="scene"></div>
  <div class="title" id="title"></div>
  <div class="controls">
    <button id="playPause" type="button" aria-label="Play or pause">II</button>
    <input id="timeline" type="range" min="0" max="0" value="0" step="1" aria-label="Timeline" />
    <div id="frameLabel" class="frame-label">0 / 0</div>
  </div>
  <script id="motion-data" type="application/json">{motion_json}</script>
  <script type="module">
{three_source}
{viewer_js}
  </script>
</body>
</html>"""


def iframe_html_for_motion(
    motion_data: dict[str, Any] | None,
    *,
    title: str = "",
    height: int = 360,
) -> str:
    """Wrap a viewer document in an iframe suitable for gr.HTML."""
    if not motion_data:
        escaped = html.escape(title or "No motion available")
        return (
            f'<div style="height:{height}px;display:grid;place-items:center;'
            'background:#161616;color:#ddd;border-radius:8px;">'
            f"{escaped}</div>"
        )

    document = _viewer_document(motion_data, title)
    escaped_doc = html.escape(document, quote=True)
    return (
        f'<iframe srcdoc="{escaped_doc}" width="100%" height="{height}" '
        'style="border:0;border-radius:8px;background:#161616;display:block;" '
        'loading="lazy"></iframe>'
    )


def get_bvh_viewer_html(
    bvh_path: str,
    *,
    title: str = "",
    height: int = 360,
    max_frames: int = 300,
    frame_stride: int = 1,
) -> str:
    """Return Gradio-ready HTML for a BVH file."""
    try:
        motion_data = bvh_to_stick_json(
            bvh_path,
            max_frames=max_frames,
            frame_stride=frame_stride,
        )
    except Exception as exc:
        print(f"[viewer] Failed to load BVH: {bvh_path}  {exc}")
        motion_data = None
    return iframe_html_for_motion(motion_data, title=title, height=height)
