// Realistic 3D anatomical heart landing visualization using PBR medical GLB,
// biological tissue lighting/subsurface sheen, vertex-level cardiac cycle, OrbitControls,
// and graceful image fallback.

const rootEl = document.getElementById("hero-root");
const canvasEl = document.getElementById("scene-canvas");
const fallbackWrap = document.getElementById("fallback-heart-wrap");
const statusBadge = document.getElementById("hero-status-badge");
const enterBtn = document.getElementById("enter-dashboard-btn");

function sendToStreamlit(type, payload = {}) {
  try {
    window.parent.postMessage(
      { isStreamlitMessage: true, type, apiVersion: 1, ...payload },
      "*"
    );
  } catch (_) {
    // Standalone browser testing outside Streamlit ignores postMessage errors.
  }
}

function setFrameHeight() {
  const h = rootEl ? rootEl.getBoundingClientRect().height : 720;
  sendToStreamlit("streamlit:setFrameHeight", { height: Math.ceil(h) });
}

function smoothScrollToDashboard() {
  try {
    const pDoc = window.parent && window.parent.document;
    if (pDoc) {
      const anchor = pDoc.getElementById("pulse-dashboard-anchor");
      if (anchor) {
        anchor.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
      const scroller =
        pDoc.querySelector('[data-testid="stAppViewContainer"]') ||
        pDoc.documentElement;
      if (scroller) {
        scroller.scrollBy({
          top: Math.round(window.parent.innerHeight * 0.85),
          behavior: "smooth",
        });
        return;
      }
    }
  } catch (_) {}
  sendToStreamlit("streamlit:setComponentValue", {
    value: { action: "enter_dashboard", ts: Date.now() },
  });
}

if (enterBtn) {
  enterBtn.addEventListener("click", smoothScrollToDashboard);
}

// Natural cardiac contraction/relaxation curves in normalized [0, 1) cycle phase:
// Fast systolic inward squeeze (~0.12..0.34), gradual diastolic passive filling (~0.40..0.95).
function ventricularContraction(phase01) {
  const systole = Math.exp(-Math.pow((phase01 - 0.22) / 0.095, 2));
  const diastoleRelax = -0.35 * Math.exp(-Math.pow((phase01 - 0.62) / 0.20, 2));
  return systole + diastoleRelax;
}

function arterialDistension(phase01) {
  // Great vessels expand gently right after ventricular systole ejects stroke volume.
  return Math.exp(-Math.pow(((phase01 - 0.28 + 1.0) % 1.0) / 0.11, 2));
}

const state = {
  bpm: 60.0,
  targetBpm: 60.0,
  isLive: false,
  confidence: 0.0,
  beatPhase: 0.0,
  mouseX: 0.0,
  mouseY: 0.0,
  rafId: null,
  cleanupFns: [],
};

window.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || msg.type !== "streamlit:render") return;
  const args = msg.args || {};
  if (typeof args.height === "number" && rootEl) {
    rootEl.style.height = `${Math.max(460, args.height)}px`;
  }
  if (typeof args.bpm === "number" && Number.isFinite(args.bpm) && args.bpm > 25) {
    state.targetBpm = args.bpm;
  }
  if (typeof args.camera_active === "boolean") {
    state.isLive = args.camera_active;
    if (!state.isLive) state.targetBpm = 60.0;
  }
  if (typeof args.confidence === "number") {
    state.confidence = args.confidence;
  }
  if (statusBadge) {
    statusBadge.textContent = state.isLive
      ? `Anatomical Heart • Live Sync (${state.targetBpm.toFixed(1)} BPM)`
      : "Anatomical Heart • Physiological Cycle";
  }
  setFrameHeight();
});

function showImageFallback(reason) {
  if (fallbackWrap) fallbackWrap.classList.add("active");
  if (statusBadge && reason) statusBadge.textContent = reason;
}

async function initScene() {
  sendToStreamlit("streamlit:componentReady");
  setFrameHeight();

  let THREE, GLTFLoader, OrbitControls, RoomEnvironment;
  try {
    THREE = await import("three");
    const [gltfMod, ctrlMod, envMod] = await Promise.all([
      import("three/addons/loaders/GLTFLoader.js"),
      import("three/addons/controls/OrbitControls.js"),
      import("three/addons/environments/RoomEnvironment.js"),
    ]);
    GLTFLoader = gltfMod.GLTFLoader;
    OrbitControls = ctrlMod.OrbitControls;
    RoomEnvironment = envMod.RoomEnvironment;
  } catch (_) {
    showImageFallback("Anatomical Reference Mode");
    return;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas: canvasEl,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
  } catch (_) {
    showImageFallback("Anatomical Reference Mode");
    return;
  }

  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x04060b, 0.08);

  // Subtle studio IBL environment so moist epicardial tissue has organic surface sheen (not metallic)
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  scene.environmentIntensity = 0.42;

  const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.1, 50);
  const defaultCamPos = new THREE.Vector3(0.0, 0.12, 3.95);
  camera.position.copy(defaultCamPos);

  const controls = new OrbitControls(camera, canvasEl);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.enableZoom = true;
  controls.zoomSpeed = 0.78;
  controls.minDistance = 2.15;
  controls.maxDistance = 6.0;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.48;
  controls.target.set(0, 0.02, 0);
  controls.update();

  function resetCameraView() {
    camera.position.copy(defaultCamPos);
    camera.position.z = rootEl.clientWidth < 640 ? 4.75 : 3.95;
    controls.target.set(0, 0.02, 0);
    controls.update();
  }
  canvasEl.addEventListener("dblclick", resetCameraView);
  state.cleanupFns.push(() => canvasEl.removeEventListener("dblclick", resetCameraView));

  function resize() {
    const w = rootEl.clientWidth || window.innerWidth;
    const h = rootEl.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    if (camera.position.distanceTo(controls.target) > 3.6) {
      camera.position.z = w < 640 ? 4.75 : 3.95;
    }
    camera.updateProjectionMatrix();
    setFrameHeight();
  }
  resize();
  window.addEventListener("resize", resize);
  state.cleanupFns.push(() => window.removeEventListener("resize", resize));

  // Medical visualization lighting: soft key light, subtle cool fill, warm subsurface crimson back-scatter
  const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x2b0b12, 0.55);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xfff5f5, 2.05);
  keyLight.position.set(2.8, 3.6, 3.8);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const coolFill = new THREE.DirectionalLight(0x93c5fd, 0.72);
  coolFill.position.set(-3.4, 1.2, 2.2);
  scene.add(coolFill);

  const subsurfaceBackLight = new THREE.PointLight(0xbe123c, 2.8, 7.5, 1.5);
  subsurfaceBackLight.position.set(-0.6, -0.35, -2.1);
  scene.add(subsurfaceBackLight);

  const rimLight = new THREE.DirectionalLight(0xfda4af, 0.95);
  rimLight.position.set(0.5, 2.6, -3.2);
  scene.add(rimLight);

  // Restraint: minimal fine atmospheric micro-particles (no distractingly bright glow orbs)
  const pCount = window.innerWidth < 640 ? 45 : 85;
  const pPos = new Float32Array(pCount * 3);
  const pSpeed = new Float32Array(pCount);
  for (let i = 0; i < pCount; i++) {
    pPos[i * 3] = (Math.random() - 0.5) * 8.5;
    pPos[i * 3 + 1] = (Math.random() - 0.5) * 6.0;
    pPos[i * 3 + 2] = (Math.random() - 0.5) * 4.5 - 0.8;
    pSpeed[i] = 0.05 + Math.random() * 0.14;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
  const pMat = new THREE.PointsMaterial({
    color: 0xe2e8f0,
    size: 0.025,
    transparent: true,
    opacity: 0.35,
    depthWrite: false,
  });
  const particles = new THREE.Points(pGeo, pMat);
  scene.add(particles);

  const parallaxGroup = new THREE.Group();
  scene.add(parallaxGroup);

  // Anatomical heart deform drivers populated once GLB finishes loading
  const animatedMeshes = [];

  function buildReferenceFallbackInThree() {
    const texLoader = new THREE.TextureLoader();
    texLoader.load(
      "./assets/heart_ref.jpg",
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        const plane = new THREE.Mesh(
          new THREE.CircleGeometry(1.38, 64),
          new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.94 })
        );
        parallaxGroup.add(plane);
      },
      undefined,
      () => showImageFallback("Anatomical Reference Mode")
    );
  }

  const gltfLoader = new GLTFLoader();
  gltfLoader.load(
    "./assets/heart.glb",
    (gltf) => {
      const model = gltf.scene;

      // Center & normalize anatomical heart cleanly at origin
      const box = new THREE.Box3().setFromObject(model);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z) || 1.0;
      const targetScale = 2.38 / maxDim;
      model.scale.setScalar(targetScale);
      model.position.copy(center).multiplyScalar(-targetScale);

      model.traverse((obj) => {
        if (!obj.isMesh) return;
        const oldMat = obj.material;
        // Realistic moist biological cardiac tissue with subtle subsurface scatter sheen (non-metallic)
        const physMat = new THREE.MeshPhysicalMaterial({
          map: oldMat?.map || null,
          normalMap: oldMat?.normalMap || null,
          normalScale: new THREE.Vector2(1.25, 1.25),
          roughnessMap: oldMat?.roughnessMap || null,
          aoMap: oldMat?.aoMap || null,
          color: oldMat?.map ? new THREE.Color(0xffffff) : new THREE.Color(0xa83848),
          metalness: 0.0,
          roughness: 0.44,
          clearcoat: 0.34,
          clearcoatRoughness: 0.30,
          sheen: 0.48,
          sheenRoughness: 0.58,
          sheenColor: new THREE.Color(0x9f1239),
          envMapIntensity: 0.55,
          side: THREE.DoubleSide,
        });
        obj.material = physMat;
        obj.castShadow = true;
        obj.receiveShadow = true;

        const geo = obj.geometry;
        const posAttr = geo.attributes.position;
        if (posAttr) {
          geo.computeBoundingBox();
          const b = geo.boundingBox;
          const baseCopy = new Float32Array(posAttr.array.length);
          baseCopy.set(posAttr.array);
          const centerLocal = b.getCenter(new THREE.Vector3());
          animatedMeshes.push({
            geo,
            posAttr,
            baseCopy,
            yMin: b.min.y,
            ySpan: Math.max(1e-4, b.max.y - b.min.y),
            cx: centerLocal.x,
            cy: centerLocal.y,
            cz: centerLocal.z,
          });
        }
      });

      parallaxGroup.add(model);
    },
    undefined,
    () => {
      buildReferenceFallbackInThree();
    }
  );

  function onMouseMove(e) {
    const rect = rootEl.getBoundingClientRect();
    state.mouseX = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2.0;
    state.mouseY = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2.0;
  }
  rootEl.addEventListener("mousemove", onMouseMove);
  state.cleanupFns.push(() => rootEl.removeEventListener("mousemove", onMouseMove));

  let lastTime = performance.now();
  function animate(now) {
    state.rafId = requestAnimationFrame(animate);
    const dt = Math.min(0.08, Math.max(0.001, (now - lastTime) / 1000.0));
    lastTime = now;

    // Smooth BPM transitions before computing cardiac phase
    state.bpm += (state.targetBpm - state.bpm) * Math.min(1.0, dt * 3.0);
    const beatInterval = 60.0 / Math.max(35.0, Math.min(200.0, state.bpm));
    state.beatPhase = (state.beatPhase + dt / beatInterval) % 1.0;

    // Differential chamber-aware cardiac vertex animation (no cartoonish whole-heart bounce)
    const ventWave = ventricularContraction(state.beatPhase);
    const atrialWave = ventricularContraction((state.beatPhase + 0.16) % 1.0);
    const vesselWave = arterialDistension(state.beatPhase);
    const ampScale = state.isLive ? 1.15 : 0.90;

    for (const item of animatedMeshes) {
      const arr = item.posAttr.array;
      const base = item.baseCopy;
      const count = item.posAttr.count;
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        const bx = base[i3];
        const by = base[i3 + 1];
        const bz = base[i3 + 2];

        const yNorm = (by - item.yMin) / item.ySpan; // 0 = apex, 1 = great vessels top
        let radialDelta = 0.0;
        let twistRad = 0.0;

        if (yNorm < 0.56) {
          // Ventricles squeeze inward during systole and expand smoothly in diastole
          const ventWeight = Math.sin(Math.min(1.0, yNorm / 0.56) * Math.PI * 0.85);
          radialDelta = -0.036 * ventWave * ventWeight * ampScale;
          twistRad = 0.022 * ventWave * (1.0 - yNorm) * ampScale;
        } else if (yNorm < 0.78) {
          // Atria contract subtly ahead of ventricles
          const atrialWeight = 1.0 - Math.abs(yNorm - 0.67) / 0.12;
          radialDelta = -0.022 * atrialWave * Math.max(0.0, atrialWeight) * ampScale;
        } else {
          // Ascending aorta, pulmonary artery, vena cava: subtle arterial pressure distension
          const vWeight = Math.min(1.0, (yNorm - 0.78) / 0.18) * (1.0 - Math.max(0.0, (yNorm - 0.92) / 0.12));
          radialDelta = 0.018 * vesselWave * Math.max(0.0, vWeight) * ampScale;
        }

        const dx = bx - item.cx;
        const dy = by - item.cy;
        const dz = bz - item.cz;

        const cosT = Math.cos(twistRad);
        const sinT = Math.sin(twistRad);
        const rx = dx * cosT - dz * sinT;
        const rz = dx * sinT + dz * cosT;

        arr[i3] = item.cx + rx * (1.0 + radialDelta);
        arr[i3 + 1] = item.cy + dy * (1.0 + radialDelta * 0.35);
        arr[i3 + 2] = item.cz + rz * (1.0 + radialDelta);
      }
      item.posAttr.needsUpdate = true;
    }

    // Gentle parallax offset without fighting user OrbitControls
    const px = state.mouseX * 0.09;
    const py = -state.mouseY * 0.06;
    parallaxGroup.position.x += (px - parallaxGroup.position.x) * Math.min(1.0, dt * 4.0);
    parallaxGroup.position.y += (py - parallaxGroup.position.y) * Math.min(1.0, dt * 4.0);
    subsurfaceBackLight.intensity = 2.4 + Math.max(0.0, ventWave) * 1.1;

    const pAttr = pGeo.getAttribute("position");
    for (let i = 0; i < pCount; i++) {
      let y = pAttr.getY(i) + pSpeed[i] * dt;
      if (y > 3.0) y = -3.0;
      pAttr.setY(i, y);
    }
    pAttr.needsUpdate = true;

    controls.update();
    renderer.render(scene, camera);
  }
  state.rafId = requestAnimationFrame(animate);

  state.cleanupFns.push(() => {
    if (state.rafId !== null) cancelAnimationFrame(state.rafId);
    controls.dispose();
    pGeo.dispose();
    pMat.dispose();
    envTex.dispose();
    pmrem.dispose();
    renderer.dispose();
  });
}

window.addEventListener("beforeunload", () => {
  for (const fn of state.cleanupFns) {
    try {
      fn();
    } catch (_) {}
  }
});

initScene();
