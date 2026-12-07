// Interactive 3D viewer for planned trajectories in the four simulated scenes.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const root = document.getElementById('scene-viewer');
const canvasWrap = root.querySelector('.viewer-canvas');
const status = root.querySelector('.viewer-status');
const tabs = [...root.querySelectorAll('[data-scene]')];
const xrayBtn = root.querySelector('[data-action="xray"]');
const resetBtn = root.querySelector('[data-action="reset"]');

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
canvasWrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf3f5f8);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(3, 6, 4);
scene.add(sun);

const camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.01, 200);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

const FLIP_Y = new Set(['statues']);
const draco = new DRACOLoader();
draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
const loader = new GLTFLoader();
loader.setDRACOLoader(draco);
const cache = new Map();
let current = null;
let xray = false;
let homeView = null;

function pathColor(i, n) {
  return new THREE.Color().setHSL(i / n, 0.75, 0.55);
}

function buildPaths(data) {
  const group = new THREE.Group();
  const n = data.paths.length;
  const r = data.radius || 0.05;
  const endGeo = new THREE.SphereGeometry(r * 1.15, 16, 12);
  data.paths.forEach((pts, i) => {
    const v = pts.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    if (v.length < 2) return;
    const curve = new THREE.CatmullRomCurve3(v, false, 'centripetal');
    const geo = new THREE.TubeGeometry(curve, Math.max(32, v.length * 4), r, 10, false);
    const mat = new THREE.MeshStandardMaterial({ color: pathColor(i, n), roughness: 0.5 });
    group.add(new THREE.Mesh(geo, mat));
    const s = new THREE.Mesh(endGeo, new THREE.MeshStandardMaterial({ color: 0x22c55e }));
    s.position.copy(v[0]);
    const g = new THREE.Mesh(endGeo, new THREE.MeshStandardMaterial({ color: 0xef4444 }));
    g.position.copy(v[v.length - 1]);
    group.add(s, g);
  });
  return group;
}

async function loadScene(name) {
  if (cache.has(name)) return cache.get(name);
  const [gltf, data] = await Promise.all([
    loader.loadAsync(`static/3d/${name}.glb`),
    fetch(`static/3d/${name}_paths.json`).then((r) => r.json()),
  ]);
  const meshes = [];
  gltf.scene.traverse((o) => {
    if (o.isMesh) {
      o.geometry.computeVertexNormals();
      o.material = new THREE.MeshStandardMaterial({
        vertexColors: !!o.geometry.attributes.color,
        color: o.geometry.attributes.color ? 0xffffff : 0xb0aaa0,
        roughness: 0.9,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 1,
      });
      meshes.push(o);
    }
  });
  const group = new THREE.Group();
  const paths = buildPaths(data);
  group.add(gltf.scene, paths);
  // The Statues dataset is stored y-down. Rotate mesh and paths together so the ground is at the bottom.
  if (FLIP_Y.has(name)) group.rotation.x = Math.PI;
  const entry = { group, meshes, paths };
  cache.set(name, entry);
  return entry;
}

function frame(entry) {
  const box = new THREE.Box3().setFromObject(entry.group);
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  const dir = new THREE.Vector3(1, 0.9, 1.1).normalize();
  homeView = { pos: center.clone().add(dir.multiplyScalar(size * 0.7)), target: center };
  resetView();
}

function resetView() {
  if (!homeView) return;
  camera.position.copy(homeView.pos);
  controls.target.copy(homeView.target);
  controls.update();
}

function applyXray() {
  if (!current) return;
  current.meshes.forEach((m) => {
    m.material.opacity = xray ? 0.25 : 1;
    m.material.depthWrite = !xray;
  });
  xrayBtn.classList.toggle('is-active', xray);
}

async function show(name) {
  tabs.forEach((t) => t.classList.toggle('is-active', t.dataset.scene === name));
  status.textContent = 'Loading…';
  status.hidden = false;
  try {
    const entry = await loadScene(name);
    if (current) scene.remove(current.group);
    current = entry;
    scene.add(entry.group);
    applyXray();
    frame(entry);
    status.hidden = true;
  } catch (e) {
    status.textContent = 'Could not load the 3D scene.';
    console.error(e);
  }
}

function resize() {
  const w = canvasWrap.clientWidth;
  const h = Math.round(w * 9 / 16);
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

tabs.forEach((t) => t.addEventListener('click', () => show(t.dataset.scene)));
xrayBtn.addEventListener('click', () => { xray = !xray; applyXray(); });
resetBtn.addEventListener('click', resetView);
window.addEventListener('resize', resize);
resize();

let visible = false;
new IntersectionObserver((entries) => {
  visible = entries[0].isIntersecting;
  if (visible && !current) show(tabs[0].dataset.scene);
}, { rootMargin: '200px' }).observe(root);

renderer.setAnimationLoop(() => {
  if (!visible) return;
  controls.update();
  renderer.render(scene, camera);
});
