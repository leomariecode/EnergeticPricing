// The year as a landscape: days along x, hours along z, price as height and color.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const LENGTH = 14, DEPTH = 5, HEIGHT = 3;
const css = (name) => new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());

export class Relief {
  constructor(box, { hover, open }) {
    this.box = box;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const canvas = this.renderer.domElement;
    canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "Prices of the year in 3D, by day and hour");
    box.replaceChildren(canvas);
    this.scene = new THREE.Scene();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xaaaaaa, 1.9));
    const sun = new THREE.DirectionalLight(0xffffff, 1.5);
    sun.position.set(-6, 9, 4); this.scene.add(sun);
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 200);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableZoom: false, enablePan: false, maxPolarAngle: 1.5, minDistance: 6, maxDistance: 60 });
    canvas.style.touchAction = "pan-y";  // the page still scrolls on a phone
    this.controls.addEventListener("change", () => this.render());
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.85 });
    this.mesh = null; this.labels = new THREE.Group(); this.scene.add(this.labels);

    let down = null;
    const ray = new THREE.Raycaster();
    const pick = (e) => {
      const r = canvas.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), this.camera);
      const hit = this.mesh && ray.intersectObject(this.mesh)[0];
      if (!hit) return null;
      const n = this.days.length, day = this.days[Math.round((hit.point.x / LENGTH + 0.5) * (n - 1))];
      const hour = Math.round((hit.point.z / DEPTH + 0.5) * 23);
      return { key: day.key, hour, value: day.values?.[hour] };
    };
    canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; hover(); });
    canvas.addEventListener("pointermove", (e) => { if (e.buttons) return; const p = pick(e); p ? hover(e.clientX, e.clientY, p.key, p.hour, p.value) : hover(); });
    canvas.addEventListener("pointerleave", () => hover());
    canvas.addEventListener("click", (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;  // a drag, not a click
      const p = pick(e); if (p) open(p.key);
    });
    new ResizeObserver(() => this.resize()).observe(box);
    this.resize(); this.reset();
  }

  /** days: [{ key, values: 24 prices or null }], range: lowest and highest price of the year. */
  show(days, range) {
    this.days = days; this.range = [Math.min(0, range[0]), range[1]];
    this.build();
  }

  height(v) { return (v / (this.range[1] - this.range[0])) * HEIGHT; }

  build() {
    if (this.mesh) { this.scene.remove(this.mesh); this.mesh.geometry.dispose(); }
    const n = this.days.length, position = [], color = [], index = [];
    const cold = css("--cold"), mid = css("--mid"), hot = css("--hot"), hottest = css("--hottest");
    const shade = (v) => (v < 0 ? mid.clone().lerp(cold, Math.min(1, -v / 100))
      : v < 300 ? mid.clone().lerp(hot, v / 300) : hot.clone().lerp(hottest, Math.min(1, (v - 300) / 200)));
    const known = (i, h) => this.days[i].values?.[h] != null;
    this.days.forEach((d, i) => {
      for (let h = 0; h < 24; h++) {
        const v = d.values?.[h] ?? 0, c = shade(v);
        position.push((i / Math.max(1, n - 1) - 0.5) * LENGTH, this.height(v), (h / 23 - 0.5) * DEPTH);
        color.push(c.r, c.g, c.b);
        // Missing prices leave a hole.
        if (i && h && known(i, h) && known(i - 1, h) && known(i, h - 1) && known(i - 1, h - 1)) {
          const a = i * 24 + h, b = a - 24;
          index.push(b - 1, b, a, b - 1, a, a - 1);
        }
      }
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(color, 3));
    g.setIndex(index); g.computeVertexNormals();
    this.mesh = new THREE.Mesh(g, this.material); this.scene.add(this.mesh);
    this.annotate(); this.render();
  }

  annotate() {
    for (const o of this.labels.children) { o.geometry?.dispose(); o.material.map?.dispose(); o.material.dispose(); }
    this.labels.clear();
    const n = this.days.length, front = DEPTH / 2, left = -LENGTH / 2, ink = css("--soft"), axis = css("--axis");
    const line = (...p) => this.labels.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(p.map((q) => new THREE.Vector3(...q))),
      new THREE.LineBasicMaterial({ color: axis })));
    line([left, 0, front], [-left, 0, front], [-left, 0, -front], [left, 0, -front], [left, 0, front]);
    this.days.forEach((d, i) => {
      if (!d.key.endsWith("-15")) return;
      const name = new Intl.DateTimeFormat("en-GB", { month: "short", timeZone: "UTC" }).format(new Date(d.key));
      this.label(name, ink, [(i / (n - 1) - 0.5) * LENGTH, 0, front + 0.5]);
    });
    for (const h of [0, 6, 12, 18, 23]) this.label(`${h}:00`, ink, [left - 0.6, 0, (h / 23 - 0.5) * DEPTH]);
    const top = Math.floor(this.range[1] / 200) * 200;
    line([left, 0, -front], [left, this.height(top), -front]);
    for (let v = 200; v <= top; v += 200) { this.label(`${v} €`, ink, [left - 0.65, this.height(v), -front]); line([left - 0.12, this.height(v), -front], [left, this.height(v), -front]); }
  }

  label(content, ink, at) {
    const c = document.createElement("canvas"), k = c.getContext("2d");
    c.width = 256; c.height = 96;
    k.font = "500 50px system-ui, sans-serif"; k.textAlign = "center"; k.textBaseline = "middle"; k.fillStyle = `#${ink.getHexString()}`;
    k.fillText(content, 128, 48);
    const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthWrite: false }));
    s.scale.set(1.3, 0.49, 1); s.position.set(...at); this.labels.add(s);
  }

  recolor() { if (this.days) this.build(); }

  reset() {
    // Far enough for the whole year to fit, also on a narrow screen.
    const far = Math.max(1, 2.1 / this.camera.aspect);
    this.controls.target.set(-0.4, 0.2, 0.3);
    this.camera.position.set(-3.2 * far, 6.6 * far, 10.6 * far);
    this.controls.update(); this.render();
  }

  zoom(factor) {
    const t = this.controls.target;
    this.camera.position.sub(t).multiplyScalar(factor).clampLength(6, 60).add(t);
    this.controls.update(); this.render();
  }

  resize() {
    const w = this.box.clientWidth, h = this.box.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h); this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.render();
  }

  render() { this.renderer.render(this.scene, this.camera); }
}
