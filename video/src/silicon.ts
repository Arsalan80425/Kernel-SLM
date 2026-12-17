import * as T from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { mix, seed, smooth } from "./theme";

type Point = [number, number, number];
export const taps: Point[] = [
  [-2.91, 0.99, 0],
  [-1.32, 1.02, 0.41],
  [0.28, 1.025, -0.35],
  [1.51, 1.04, 0.31],
];
const route: Point[] = [
  taps[0],
  [-2.45, 0.99, 0],
  [-2.04, 1.02, 0.41],
  taps[1],
  [-0.88, 1.02, 0.41],
  [-0.12, 1.025, -0.35],
  taps[2],
  [0.65, 1.025, -0.35],
  [1.31, 1.04, 0.31],
  taps[3],
];

// A single lens from the first incoming particles through the macro cut.
// Offset the film gate so the die can travel left without tilting the label plane.
export function lens(f: number) {
  const push = smooth(f, 366, 105);
  const macro = smooth(f, 615, 85);
  const dolly = smooth(f, 129, 263);
  const t = (f - 420) / 240;
  const az = 0.98 - 0.29 * dolly - 0.24 * push + 0.24 * t * push + 0.46 * macro;
  const el = 0.46 + 0.095 * dolly + 0.2 * push - 0.085 * t * push - 0.37 * macro;
  const radius = 25.2 - 4 * dolly - 7.1 * push - 1.1 * t * push - 5.55 * macro;
  const pc = new T.PerspectiveCamera(29, 16 / 9, 0.05, 100);
  const aim = new T.Vector3(1.04 * macro, 0.46 + 0.17 * push + 0.21 * macro, 0);
  pc.position
    .set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el))
    .multiplyScalar(radius)
    .add(aim);
  pc.lookAt(aim);
  const cx = mix(1361 - 28 * dolly, 956 - 24 * t, push) + 314 * macro;
  const cy = mix(536, 479 - 10 * t, push) + 99 * macro;
  pc.setViewOffset(1920, 1080, 960 - cx, 540 - cy, 1920, 1080);
  pc.updateMatrixWorld();
  return pc;
}

export function project(camera: T.PerspectiveCamera, xyz: Point) {
  const q = new T.Vector3(...xyz).project(camera);
  return { x: 960 * (1 + q.x), y: 540 * (1 - q.y) };
}

// The material uses two strip softboxes, a cool overhead fill and a grazing
// light. The lobe moves with the view vector, including across the chamfers.
const metalVertex = `
varying vec3 P, N, albedo;
void main(){
  vec4 world=modelMatrix*instanceMatrix*vec4(position,1.);
  P=world.xyz;
  mat3 basis=mat3(instanceMatrix);
  vec3 s=vec3(dot(basis[0],basis[0]),dot(basis[1],basis[1]),dot(basis[2],basis[2]));
  N=normalize(basis*(normal/s));
  albedo=instanceColor;
  gl_Position=projectionMatrix*viewMatrix*world;
}`;

const metalFragment = `
varying vec3 P, N, albedo;
uniform float sec, busPower;
float sq(float x){return x*x;}
void main(){
  vec3 n=normalize(N);
  vec3 v=normalize(cameraPosition-P);
  vec3 r=reflect(-v,n);
  vec3 key=normalize(vec3(-4.+1.9*sin(sec*.4),7.,-4.9)-P);
  vec3 kick=normalize(vec3(4.2,2.,-1.)-P);
  float nl=max(0.,dot(n,key));
  float fresnel=pow(1.-abs(dot(n,v)),3.);
  float edge=4.*abs(n.y)*(1.-abs(n.y));
  float soft=exp(-sq((r.x+.38+sin(sec*.38)*.18)*5.))*smoothstep(-.3,.8,r.y);
  float streak=exp(-sq((r.z+.51)*21.))*smoothstep(.0,.8,r.y);
  float gloss=pow(max(0.,dot(key,r)),30.);
  float rim=pow(max(0.,dot(kick,r)),11.);
  float flank=exp(-sq((r.x-.77)*5.));
  float falloff=1.-.74*smoothstep(2.7,6.4,length(P.xz));
  vec3 color=albedo*(.38+.75*nl+.24*max(dot(n,kick),0.));
  vec3 sky=vec3(.52,.68,1.);
  float reflectivity=clamp(.13+albedo.b*.65,.0,.73);
  color+=reflectivity*(sky*(.36*soft+.23*streak+.63*gloss+.50*flank)+vec3(.6,.72,1.)*rim);
  color+=sky*(.12*fresnel+edge*(.11+.35*nl+.3*soft));
  float x=abs(P.x), z=abs(P.z);
  float dieShade=1.-smoothstep(.0,.46,max(x-3.55,z-2.28));
  if(P.y<.30)color*=1.-.76*dieShade;
  if(P.y<.63 && P.y>.29)color*=.65+.35*smoothstep(-.05,.22,max(x-2.17,z-2.09));
  // Reflected spill from the illuminated buses.
  float light=exp(-sq(P.z*1.58))*exp(-sq((P.x-(mod(sec*1.95,6.7)-3.48))*1.36));
  color+=busPower*light*vec3(.075,.14,.37)*smoothstep(.45,.96,P.y);
  color*=falloff*.83;
  gl_FragColor=vec4(color,1.);
}`;

type Block = { p: Point; size: Point; color: number; yaw: number };

// Batch all mechanical detail into two instanced meshes. Scales are in board units.
function hardware(scene: T.Scene, material: T.ShaderMaterial) {
  const flat: Block[] = [],
    chamfer: Block[] = [];
  function block(
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    color: number,
    bevel = false,
    yaw = 0,
  ) {
    (bevel ? chamfer : flat).push({ p: [x, y, z], size: [w, h, d], color, yaw });
  }
  function trace(x: number, z: number, u: number, v: number, y: number, c: number, width = 0.009) {
    block(
      (x + u) / 2,
      y,
      (z + v) / 2,
      Math.hypot(u - x, v - z) + 0.004,
      0.006,
      width,
      c,
      false,
      -Math.atan2(v - z, u - x),
    );
  }
  const graphite = 0x131925,
    alloy = 0x758194,
    nickel = 0x49576c,
    ink = 0x080c13,
    blue = 0x425c98;
  // Laminate, dark nickel stiffener, and interposer.
  block(0, -0.48, 0, 11.82, 0.44, 8.65, ink, true);
  block(0, -0.24, 0, 11.73, 0.055, 8.58, nickel, true);
  block(0, -0.13, 0, 11.72, 0.18, 8.56, graphite, true);
  block(0, -0.018, 0, 11.64, 0.07, 8.48, 0x101722, true);
  block(0, 0.06, 0, 8.19, 0.09, 5.98, ink, true);
  block(0, 0.15, 0, 8.02, 0.11, 5.8, 0x4b5565, true);
  block(0, 0.25, 0, 7.92, 0.14, 5.7, 0x161d27, true);
  block(0, 0.346, 0, 7.7, 0.06, 5.54, 0x657087, true);
  block(0, 0.395, 0, 7.64, 0.048, 5.48, 0x131d2d, true);
  block(0, 0.465, 0, 7.28, 0.09, 4.74, 0x070b13, true);
  block(0, 0.536, 0, 7.2, 0.055, 4.68, 0x363f52, true);
  block(0, 0.58, 0, 7.14, 0.048, 4.6, 0x121a2a, true);
  for (const side of [-1, 1]) {
    // Routed motherboard tracks and bus vias.
    for (let i = 0; i < 80; i++) {
      const z = (i - 39.5) * 0.092;
      const x = 4.16 + 0.059 * (i % 10);
      const dz = (i % 20 < 10 ? 1 : -1) * 0.28;
      const tone = i % 8 === 0 ? 0x4c6086 : 0x2d3a50;
      trace(side * 3.36, z, side * x, z, 0.022, tone);
      trace(side * x, z, side * (x + 0.28), z + dz, 0.022, tone);
      trace(side * (x + 0.28), z + dz, side * 5.7, z + dz, 0.022, tone);
      if (i % 3 === 1) block(side * 5.7, 0.033, z + dz, 0.044, 0.02, 0.044, alloy);
    }
    for (let i = 0; i < 105; i++) {
      const x = (i - 52) * 0.077;
      const z = 3.08 + (i % 9) * 0.052;
      const dx = x > 0 ? 0.33 : -0.33;
      trace(x, side * 2.7, x, side * z, 0.023, nickel);
      trace(x, side * z, x + dx, side * (z + 0.33), 0.023, nickel);
      trace(x + dx, side * (z + 0.33), x + dx, side * 4.04, 0.023, nickel);
      if (i % 4 !== 0) block(x, 0.449, side * 2.535, 0.038, 0.047, 0.188, i % 5 ? nickel : alloy);
      if (i % 3 === 0) block(x, 0.46, side * 2.534, 0.042, 0.049, 0.108, ink);
    }
    for (let i = 0; i < 11; i++) {
      const z = (i - 5) * 0.66;
      block(5.16 * side, 0.089, z, 0.69, 0.135, 0.55, ink, true);
      block(5.16 * side, 0.161, z, 0.585, 0.035, 0.485, 0x252c3a);
      for (let n = -2; n <= 2; n++) block(4.75 * side, 0.072, z + n * 0.09, 0.17, 0.05, 0.042, alloy);
    }
    for (let i = 0; i < 32; i++) {
      const x = (i - 15.5) * 0.227;
      if (i % 8 === 0) continue;
      block(x, 0.085, 3.57 * side, 0.145, 0.139, 0.406, 0x665441, true);
      block(x, 0.106, 3.57 * side, 0.16, 0.156, 0.253, 0x1d2533);
    }
    // Stacked memory packages with a thin reflective seam between layers.
    for (let m = -1; m <= 1; m++) {
      const x = side * 2.91,
        z = m * 1.44;
      block(x, 0.64, z, 1.184, 0.087, 1.375, ink, true);
      for (let j = 0; j < 4; j++) {
        block(x, 0.71 + j * 0.058, z, 1.118, 0.046, 1.312, j % 2 ? 0x232f43 : 0x344059, true);
        block(x, 0.736 + j * 0.058, z, 1.105, 0.007, 1.296, alloy);
      }
      block(x, 0.932, z, 1.127, 0.044, 1.32, 0x526180, true);
      block(x, 0.958, z, 1.076, 0.022, 1.265, 0x1a273e);
      for (let j = 0; j < 17; j++) {
        const z1 = z + (j - 8) * 0.067;
        for (const k of [-1, 1])
          block(x + k * 0.257, 0.971, z1, 0.47, 0.004, 0.048, j % 4 ? 0x25344c : 0x364761);
        trace(x - 0.42 * side, z1, x - 0.9 * side, z1, 0.615, blue, 0.013);
      }
      block(x - 0.47 * side, 0.973, z - 0.55, 0.04, 0.008, 0.084, 0xa49881);
    }
  }
  // Silicon carrier and repeating SM tiles, separated by L2 banks.
  block(0, 0.676, 0, 4.443, 0.158, 4.37, ink, true);
  block(0, 0.764, 0, 4.42, 0.032, 4.339, alloy, true);
  block(0, 0.81, 0, 4.356, 0.064, 4.268, graphite, true);
  block(0, 0.86, 0, 4.28, 0.04, 4.203, 0x364665);
  block(0, 0.89, 0, 4.23, 0.023, 4.16, 0x0d1320);
  for (let i = 0; i < 8; i++)
    for (let j = 0; j < 8; j++) {
      const x = (i - 3.5) * 0.501 + (i < 4 ? -0.044 : 0.044),
        z = (j - 3.5) * 0.508;
      const isBank = i === 1 || i === 4;
      const c = isBank ? 0x4c6096 : seed(i * 8 + j) > 0.54 ? 0x364863 : 0x2d3850;
      block(x, 0.924, z, 0.474, 0.045, 0.47, c, true);
      block(x, 0.951, z, 0.44, 0.016, 0.434, 0x10182a);
      for (let s = 0; s < 4; s++) {
        const px = x + ((s % 2) - 0.5) * 0.215,
          pz = z + (Math.floor(s / 2) - 0.5) * 0.206;
        block(px, 0.965, pz, 0.19, 0.019, 0.173, c);
        for (let n = -1; n <= 1; n++) {
          block(px, 0.977, pz + n * 0.05, 0.15, 0.007, 0.018, isBank ? 0x617cb3 : 0x4b5875);
        }
      }
      if ((i + j) % 2 === 0) block(x - 0.21, 0.973, z - 0.177, 0.018, 0.012, 0.057, 0xbdb496);
    }
  for (let n = 0; n < 5; n++) block((n - 2) * 0.025, 0.956, 0, 0.012, 0.025, 4.08, n % 2 ? blue : alloy);
  function batch(items: Block[], geometry: T.BufferGeometry) {
    const mesh = new T.InstancedMesh(geometry, material, items.length);
    const obj = new T.Object3D();
    items.forEach(({ p, size, color, yaw }, i) => {
      obj.position.set(...p);
      obj.scale.set(...size);
      obj.rotation.y = yaw;
      obj.updateMatrix();
      mesh.setMatrixAt(i, obj.matrix);
      mesh.setColorAt(i, new T.Color(color).convertLinearToSRGB());
    });
    mesh.frustumCulled = false;
    scene.add(mesh);
  }
  batch(flat, new T.BoxGeometry());
  batch(chamfer, new RoundedBoxGeometry(1, 1, 1, 1, 0.033));
}

// UV.x is distance along the path, UV.y is distance across the ribbon.
// Multiple narrow pulses travel at constant world speed over the angled joins.
function buses(scene: T.Scene, clock: { value: number }, busPower: { value: number }) {
  const positions: number[] = [],
    uvs: number[] = [],
    indices: number[] = [];
  let total = 0;
  const stops = route.map(([x, y, z], i) => {
    if (i) total += Math.hypot(x - route[i - 1][0], z - route[i - 1][2]);
    return { x, y, z, l: total };
  });
  stops.forEach(({ x, y, z, l }, i) => {
    for (const side of [-1, 1]) {
      positions.push(x, y + 0.025, z + side * 0.29);
      uvs.push(l, side);
    }
    const n = 2 * i;
    if (i) indices.push(n - 2, n - 1, n, n, n - 1, n + 1);
  });
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  g.setAttribute("uv", new T.Float32BufferAttribute(uvs, 2));
  g.setIndex(indices);
  const mat = new T.ShaderMaterial({
    uniforms: { sec: clock, busPower },
    side: T.DoubleSide,
    transparent: true,
    depthWrite: false,
    blending: T.AdditiveBlending,
    forceSinglePass: true,
    vertexShader: `varying vec2 t;
      void main(){ t=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `
      varying vec2 t; uniform float sec,busPower;
      void main(){
        float row=clamp(floor(t.y*5.+.5),-2.,2.);
        float dist=abs(t.y*5.-row);
        float line=1.-smoothstep(.04,.19,dist);
        float glow=exp(-dist*dist*1.75);
        float head=mod(1.75*sec-t.x+row*.33+row*row*.22,2.18);
        float streak=exp(-head*4.5);
        float shine=exp(-pow(abs(head-.1)*17.,2.));
        float amt=.19*line+.09*glow+streak*(1.6*line+.58*glow);
        vec3 col=mix(vec3(.21,.4,1.),vec3(.37,1.,.86),smoothstep(2.6,5.,t.x));
        gl_FragColor=vec4(amt*col+shine*glow*.83,busPower);
      }`,
  });
  scene.add(new T.Mesh(g, mat));
}

export function buildRig(canvas: HTMLCanvasElement) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(1920, 1080, false);
  const scene = new T.Scene();
  const sec = { value: 0 },
    busPower = { value: 0 };
  const metal = new T.ShaderMaterial({
    vertexShader: metalVertex,
    fragmentShader: metalFragment,
    uniforms: { sec, busPower },
  });
  hardware(scene, metal);
  buses(scene, sec, busPower);
  return {
    render(f: number) {
      sec.value = f / 30;
      busPower.value = 0.29 + 0.71 * smooth(f, 391, 54);
      renderer.render(scene, lens(f));
    },
    dispose() {
      scene.traverse((o) => {
        if (o instanceof T.Mesh) {
          o.geometry.dispose();
          o.material.dispose();
          if (o instanceof T.InstancedMesh) o.dispose();
        }
      });
      renderer.dispose();
    },
  };
}
