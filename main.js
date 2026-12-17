/* =========================================================================
   NEBULA.fluid — Real-time GPGPU fluid simulation
   -------------------------------------------------------------------------
   Técnica: solver de Navier–Stokes "incompressible" en GPU usando
   ping-pong framebuffers (half-float). El campo de velocidad se integra
   por advección semi-lagrangiana, se le añade vorticidad (confinamiento)
   y se proyecta a un campo libre de divergencia con iteraciones de Jacobi.
   Todo corre en fragment shaders; la CPU solo envía uniforms y splats.
   ========================================================================= */

"use strict";

const canvas = document.querySelector("#fluid");
const errorBox = document.querySelector("#error");
const errorMsg = document.querySelector("#error-msg");

/* ----------------------------- config ---------------------------------- */
const config = {
  SIM_RESOLUTION: 144,        // resolución del campo de velocidad
  DYE_RESOLUTION: 1024,       // resolución del tinte (color visible)
  DENSITY_DISSIPATION: 1.1,   // cómo de rápido se desvanece el color
  VELOCITY_DISSIPATION: 0.35, // fricción del fluido
  PRESSURE: 0.82,             // persistencia de la presión
  PRESSURE_ITERATIONS: 22,    // iteraciones Jacobi
  CURL: 28,                   // confinamiento de vorticidad (0 = apagado)
  SPLAT_RADIUS: 0.24,
  SPLAT_FORCE: 5200,
  SHADING: true,
  AUTO_IDLE_DELAY: 3500,      // ms sin interacción antes del auto-show
};

/* --------------------------- contexto GL -------------------------------- */
function getWebGLContext(canvas) {
  const params = {
    alpha: false,
    depth: false,
    stencil: false,
    antialias: false,
    preserveDrawingBuffer: false,
  };

  const gl = canvas.getContext("webgl2", params);
  if (!gl) return { gl: null, ext: null };

  const halfFloat = gl.getExtension("EXT_color_buffer_half_float");
  const colorBufferFloat = gl.getExtension("EXT_color_buffer_float");
  const supportLinearFiltering = gl.getExtension("OES_texture_float_linear") ||
    gl.getExtension("OES_texture_half_float_linear");

  if (!colorBufferFloat && !halfFloat) return { gl: null, ext: null };

  const halfFloatTexType = gl.HALF_FLOAT;
  let formatRGBA, formatRG, formatR;

  if (colorBufferFloat) {
    // WebGL2: float16 es filtrable de serie (core ES 3.0)
    formatRGBA = getSupportedFormat(gl, gl.RGBA16F, gl.RGBA, halfFloatTexType);
    formatRG = getSupportedFormat(gl, gl.RG16F, gl.RG, halfFloatTexType);
    formatR = getSupportedFormat(gl, gl.R16F, gl.RED, halfFloatTexType);
  } else {
    formatRGBA = getSupportedFormat(gl, gl.RGBA16F, gl.RGBA, halfFloatTexType);
    formatRG = formatRGBA;
    formatR = formatRGBA;
  }

  return {
    gl,
    ext: {
      formatRGBA,
      formatRG,
      formatR,
      halfFloatTexType,
      supportLinearFiltering: !!supportLinearFiltering,
    },
  };
}

function getSupportedFormat(gl, internalFormat, format, type) {
  if (!supportRenderTextureFormat(gl, internalFormat, format, type)) {
    return null;
  }
  return { internalFormat, format };
}

function supportRenderTextureFormat(gl, internalFormat, format, type) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, 4, 4, 0, format, type, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(texture);
  return ok;
}

const { gl, ext } = getWebGLContext(canvas);

if (!gl || !ext.formatRGBA) {
  errorMsg.textContent = gl
    ? "Tu GPU no permite renderizar a texturas half-float (EXT_color_buffer_float)."
    : "Tu navegador no soporta WebGL2. Prueba con Chrome, Edge o Firefox actualizados.";
  errorBox.classList.remove("hidden");
  throw new Error("WebGL2 / float render not supported");
}

/* ------------------------------ shaders --------------------------------- */
function compileShader(type, source, keywords) {
  if (keywords) {
    let prefix = "";
    keywords.forEach((k) => (prefix += `#define ${k}\n`));
    source = prefix + source;
  }
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

function createProgram(vs, fs) {
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.bindAttribLocation(program, 0, "aPosition");
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.error(gl.getProgramInfoLog(program));
  }
  return program;
}

function getUniforms(program) {
  const uniforms = {};
  const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i++) {
    const name = gl.getActiveUniform(program, i).name;
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  return uniforms;
}

class Program {
  constructor(vs, fs) {
    this.program = createProgram(vs, fs);
    this.uniforms = getUniforms(this.program);
  }
  bind() {
    gl.useProgram(this.program);
  }
}

const baseVertexShader = compileShader(gl.VERTEX_SHADER, `
  precision highp float;
  attribute vec2 aPosition;
  varying vec2 vUv;
  varying vec2 vL;
  varying vec2 vR;
  varying vec2 vT;
  varying vec2 vB;
  uniform vec2 texelSize;
  void main () {
    vUv = aPosition * 0.5 + 0.5;
    vL = vUv - vec2(texelSize.x, 0.0);
    vR = vUv + vec2(texelSize.x, 0.0);
    vT = vUv + vec2(0.0, texelSize.y);
    vB = vUv - vec2(0.0, texelSize.y);
    gl_Position = vec4(aPosition, 0.0, 1.0);
  }
`);

const clearShader = compileShader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  precision mediump sampler2D;
  varying highp vec2 vUv;
  uniform sampler2D uTexture;
  uniform float value;
  void main () {
    gl_FragColor = value * texture2D(uTexture, vUv);
  }
`);

const splatShader = compileShader(gl.FRAGMENT_SHADER, `
  precision highp float;
  precision highp sampler2D;
  varying vec2 vUv;
  uniform sampler2D uTarget;
  uniform float aspectRatio;
  uniform vec3 color;
  uniform vec2 point;
  uniform float radius;
  void main () {
    vec2 p = vUv - point.xy;
    p.x *= aspectRatio;
    vec3 splat = exp(-dot(p, p) / radius) * color;
    vec3 base = texture2D(uTarget, vUv).xyz;
    gl_FragColor = vec4(base + splat, 1.0);
  }
`);

const advectionShader = compileShader(gl.FRAGMENT_SHADER, `
  precision highp float;
  precision highp sampler2D;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform sampler2D uSource;
  uniform vec2 texelSize;
  uniform float dt;
  uniform float dissipation;
  void main () {
    vec2 coord = vUv - dt * texture2D(uVelocity, vUv).xy * texelSize;
    vec4 result = texture2D(uSource, coord);
    float decay = 1.0 + dissipation * dt;
    gl_FragColor = result / decay;
  }
`, ext.supportLinearFiltering ? null : ["MANUAL_FILTERING"]);

const divergenceShader = compileShader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  precision mediump sampler2D;
  varying highp vec2 vUv;
  varying highp vec2 vL;
  varying highp vec2 vR;
  varying highp vec2 vT;
  varying highp vec2 vB;
  uniform sampler2D uVelocity;
  void main () {
    float L = texture2D(uVelocity, vL).x;
    float R = texture2D(uVelocity, vR).x;
    float T = texture2D(uVelocity, vT).y;
    float B = texture2D(uVelocity, vB).y;
    vec2 C = texture2D(uVelocity, vUv).xy;
    if (vL.x < 0.0) { L = -C.x; }
    if (vR.x > 1.0) { R = -C.x; }
    if (vT.y > 1.0) { T = -C.y; }
    if (vB.y < 0.0) { B = -C.y; }
    float div = 0.5 * (R - L + T - B);
    gl_FragColor = vec4(div, 0.0, 0.0, 1.0);
  }
`);

const curlShader = compileShader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  precision mediump sampler2D;
  varying highp vec2 vUv;
  varying highp vec2 vL;
  varying highp vec2 vR;
  varying highp vec2 vT;
  varying highp vec2 vB;
  uniform sampler2D uVelocity;
  void main () {
    float L = texture2D(uVelocity, vL).y;
    float R = texture2D(uVelocity, vR).y;
    float T = texture2D(uVelocity, vT).x;
    float B = texture2D(uVelocity, vB).x;
    float vorticity = R - L - T + B;
    gl_FragColor = vec4(0.5 * vorticity, 0.0, 0.0, 1.0);
  }
`);

const vorticityShader = compileShader(gl.FRAGMENT_SHADER, `
  precision highp float;
  precision highp sampler2D;
  varying vec2 vUv;
  varying vec2 vL;
  varying vec2 vR;
  varying vec2 vT;
  varying vec2 vB;
  uniform sampler2D uVelocity;
  uniform sampler2D uCurl;
  uniform float curl;
  uniform float dt;
  void main () {
    float L = texture2D(uCurl, vL).x;
    float R = texture2D(uCurl, vR).x;
    float T = texture2D(uCurl, vT).x;
    float B = texture2D(uCurl, vB).x;
    float C = texture2D(uCurl, vUv).x;
    vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
    force /= length(force) + 0.0001;
    force *= curl * C;
    force.y *= -1.0;
    vec2 velocity = texture2D(uVelocity, vUv).xy;
    velocity += force * dt;
    velocity = min(max(velocity, -1000.0), 1000.0);
    gl_FragColor = vec4(velocity, 0.0, 1.0);
  }
`);

const pressureShader = compileShader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  precision mediump sampler2D;
  varying highp vec2 vUv;
  varying highp vec2 vL;
  varying highp vec2 vR;
  varying highp vec2 vT;
  varying highp vec2 vB;
  uniform sampler2D uPressure;
  uniform sampler2D uDivergence;
  void main () {
    float L = texture2D(uPressure, vL).x;
    float R = texture2D(uPressure, vR).x;
    float T = texture2D(uPressure, vT).x;
    float B = texture2D(uPressure, vB).x;
    float divergence = texture2D(uDivergence, vUv).x;
    float pressure = (L + R + B + T - divergence) * 0.25;
    gl_FragColor = vec4(pressure, 0.0, 0.0, 1.0);
  }
`);

const gradientSubtractShader = compileShader(gl.FRAGMENT_SHADER, `
  precision mediump float;
  precision mediump sampler2D;
  varying highp vec2 vUv;
  varying highp vec2 vL;
  varying highp vec2 vR;
  varying highp vec2 vT;
  varying highp vec2 vB;
  uniform sampler2D uPressure;
  uniform sampler2D uVelocity;
  void main () {
    float L = texture2D(uPressure, vL).x;
    float R = texture2D(uPressure, vR).x;
    float T = texture2D(uPressure, vT).x;
    float B = texture2D(uPressure, vB).x;
    vec2 velocity = texture2D(uVelocity, vUv).xy;
    velocity.xy -= vec2(R - L, T - B);
    gl_FragColor = vec4(velocity, 0.0, 1.0);
  }
`);

const displayShader = compileShader(gl.FRAGMENT_SHADER, `
  precision highp float;
  precision highp sampler2D;
  varying vec2 vUv;
  varying vec2 vL;
  varying vec2 vR;
  varying vec2 vT;
  varying vec2 vB;
  uniform sampler2D uTexture;
  uniform vec2 texelSize;
  uniform float uShading;
  void main () {
    vec3 c = texture2D(uTexture, vUv).rgb;
    if (uShading > 0.5) {
      vec3 lc = texture2D(uTexture, vL).rgb;
      vec3 rc = texture2D(uTexture, vR).rgb;
      vec3 tc = texture2D(uTexture, vT).rgb;
      vec3 bc = texture2D(uTexture, vB).rgb;
      float dx = length(rc) - length(lc);
      float dy = length(tc) - length(bc);
      vec3 n = normalize(vec3(dx, dy, length(texelSize)));
      vec3 l = vec3(0.0, 0.0, 1.0);
      float diffuse = clamp(dot(n, l) + 0.7, 0.7, 1.0);
      c *= diffuse;
    }
    // sutil viñeta cinematográfica
    float d = distance(vUv, vec2(0.5));
    c *= smoothstep(0.95, 0.35, d) * 0.35 + 0.75;
    gl_FragColor = vec4(c, 1.0);
  }
`);

/* --------------------------- programas GL ------------------------------- */
const blitProgram = new Program(baseVertexShader, clearShader);
const clearProgram = blitProgram;
const splatProgram = new Program(baseVertexShader, splatShader);
const advectionProgram = new Program(baseVertexShader, advectionShader);
const divergenceProgram = new Program(baseVertexShader, divergenceShader);
const curlProgram = new Program(baseVertexShader, curlShader);
const vorticityProgram = new Program(baseVertexShader, vorticityShader);
const pressureProgram = new Program(baseVertexShader, pressureShader);
const gradienSubtractProgram = new Program(baseVertexShader, gradientSubtractShader);
const displayProgram = new Program(baseVertexShader, displayShader);

/* ------------------------------ fullscreen ------------------------------ */
const blit = (() => {
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, -1, 1, 1, 1, 1, -1]), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 0, 2, 3]), gl.STATIC_DRAW);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(0);

  return (target, clear = false) => {
    if (target == null) {
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    } else {
      gl.viewport(0, 0, target.width, target.height);
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    }
    if (clear) {
      gl.clearColor(0.0, 0.0, 0.0, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);
  };
})();

/* ----------------------------- framebuffers ----------------------------- */
function createFBO(w, h, internalFormat, format, type, filter) {
  gl.activeTexture(gl.TEXTURE0);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
  gl.viewport(0, 0, w, h);
  gl.clear(gl.COLOR_BUFFER_BIT);

  return {
    texture,
    fbo,
    width: w,
    height: h,
    texelSizeX: 1.0 / w,
    texelSizeY: 1.0 / h,
    attach(id) {
      gl.activeTexture(gl.TEXTURE0 + id);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      return id;
    },
  };
}

function createDoubleFBO(w, h, internalFormat, format, type, filter) {
  let fbo1 = createFBO(w, h, internalFormat, format, type, filter);
  let fbo2 = createFBO(w, h, internalFormat, format, type, filter);
  return {
    width: w,
    height: h,
    texelSizeX: 1.0 / w,
    texelSizeY: 1.0 / h,
    get read() { return fbo1; },
    set read(v) { fbo1 = v; },
    get write() { return fbo2; },
    set write(v) { fbo2 = v; },
    swap() {
      const temp = fbo1;
      fbo1 = fbo2;
      fbo2 = temp;
    },
  };
}

function getResolution(resolution) {
  let aspectRatio = gl.drawingBufferWidth / gl.drawingBufferHeight;
  if (aspectRatio < 1) aspectRatio = 1.0 / aspectRatio;
  const min = Math.round(resolution);
  const max = Math.round(resolution * aspectRatio);
  if (gl.drawingBufferWidth > gl.drawingBufferHeight) {
    return { width: max, height: min };
  }
  return { width: min, height: max };
}

function resizeFBOs() {
  const simRes = getResolution(config.SIM_RESOLUTION);
  const dyeRes = getResolution(config.DYE_RESOLUTION);

  velocity = createDoubleFBO(simRes.width, simRes.height, ext.formatRG.internalFormat, ext.formatRG.format, ext.halfFloatTexType, gl.LINEAR);
  pressure = createDoubleFBO(simRes.width, simRes.height, ext.formatR.internalFormat, ext.formatR.format, ext.halfFloatTexType, gl.NEAREST);
  divergence = createFBO(simRes.width, simRes.height, ext.formatR.internalFormat, ext.formatR.format, ext.halfFloatTexType, gl.NEAREST);
  curl = createFBO(simRes.width, simRes.height, ext.formatR.internalFormat, ext.formatR.format, ext.halfFloatTexType, gl.NEAREST);
  dye = createDoubleFBO(dyeRes.width, dyeRes.height, ext.formatRGBA.internalFormat, ext.formatRGBA.format, ext.halfFloatTexType, gl.LINEAR);
}

let velocity, pressure, divergence, curl, dye;

function resizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.floor(canvas.clientWidth * dpr);
  const height = Math.floor(canvas.clientHeight * dpr);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    return true;
  }
  return false;
}

resizeCanvas();
resizeFBOs();

window.addEventListener("resize", () => {
  if (resizeCanvas()) {
    // nota: rehacer FBOs borra el estado; solo lo hacemos si cambió el tamaño real
    resizeFBOs();
  }
});

/* ------------------------------- paletas -------------------------------- */
const PALETTES = [
  {
    name: "Nebula",
    hues: [265, 285, 200, 320, 180],
    sat: [0.85, 1.0],
    val: [0.9, 1.0],
  },
  {
    name: "Ember",
    hues: [18, 35, 5, 45],
    sat: [0.9, 1.0],
    val: [0.85, 1.0],
  },
  {
    name: "Aurora",
    hues: [140, 165, 190, 120],
    sat: [0.75, 1.0],
    val: [0.85, 1.0],
  },
  {
    name: "Ultraviolet",
    hues: [280, 300, 250, 320],
    sat: [0.9, 1.0],
    val: [0.9, 1.0],
  },
];

let paletteIndex = 0;

function HSVtoRGB(h, s, v) {
  let r, g, b;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q;
  }
  return { r, g, b };
}

function randomDyeColor() {
  const pal = PALETTES[paletteIndex];
  const hue = pal.hues[Math.floor(Math.random() * pal.hues.length)] / 360;
  const jitter = (Math.random() - 0.5) * 0.06;
  const s = pal.sat[0] + Math.random() * (pal.sat[1] - pal.sat[0]);
  const v = pal.val[0] + Math.random() * (pal.val[1] - pal.val[0]);
  const c = HSVtoRGB(hue + jitter, s, v);
  // factor de intensidad (los splats suman, no saturamos de golpe)
  const k = 0.15;
  return { r: c.r * k, g: c.g * k, b: c.b * k };
}

/* ------------------------------- splats --------------------------------- */
function correctRadius(radius) {
  const aspectRatio = canvas.width / canvas.height;
  if (aspectRatio > 1) radius *= aspectRatio;
  return radius;
}

function splat(x, y, dx, dy, color) {
  splatProgram.bind();
  gl.uniform1i(splatProgram.uniforms.uTarget, velocity.read.attach(0));
  gl.uniform1f(splatProgram.uniforms.aspectRatio, canvas.width / canvas.height);
  gl.uniform2f(splatProgram.uniforms.point, x, y);
  gl.uniform3f(splatProgram.uniforms.color, dx, dy, 0.0);
  gl.uniform1f(splatProgram.uniforms.radius, correctRadius(config.SPLAT_RADIUS / 100.0));
  blit(velocity.write);
  velocity.swap();

  gl.uniform1i(splatProgram.uniforms.uTarget, dye.read.attach(0));
  gl.uniform3f(splatProgram.uniforms.color, color.r, color.g, color.b);
  blit(dye.write);
  dye.swap();
}

function multipleSplats(amount) {
  for (let i = 0; i < amount; i++) {
    const color = randomDyeColor();
    color.r *= 8.0; color.g *= 8.0; color.b *= 8.0;
    const x = Math.random();
    const y = Math.random();
    const dx = 1000 * (Math.random() - 0.5);
    const dy = 1000 * (Math.random() - 0.5);
    splat(x, y, dx, dy, color);
  }
}

function clearAll() {
  clearProgram.bind();
  gl.uniform1i(clearProgram.uniforms.uTexture, pressure.read.attach(0));
  gl.uniform1f(clearProgram.uniforms.value, config.PRESSURE);
  blit(pressure.write);
  pressure.swap();

  // limpia el tinte también
  clearProgram.bind();
  gl.uniform1i(clearProgram.uniforms.uTexture, dye.read.attach(0));
  gl.uniform1f(clearProgram.uniforms.value, 0.0);
  blit(dye.write);
  dye.swap();
}

/* ----------------------------- simulación ------------------------------- */
function step(dt) {
  gl.disable(gl.BLEND);

  // curl
  curlProgram.bind();
  gl.uniform2f(curlProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  gl.uniform1i(curlProgram.uniforms.uVelocity, velocity.read.attach(0));
  blit(curl);

  // vorticity confinement
  vorticityProgram.bind();
  gl.uniform2f(vorticityProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  gl.uniform1i(vorticityProgram.uniforms.uVelocity, velocity.read.attach(0));
  gl.uniform1i(vorticityProgram.uniforms.uCurl, curl.attach(1));
  gl.uniform1f(vorticityProgram.uniforms.curl, config.CURL);
  gl.uniform1f(vorticityProgram.uniforms.dt, dt);
  blit(velocity.write);
  velocity.swap();

  // divergence
  divergenceProgram.bind();
  gl.uniform2f(divergenceProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  gl.uniform1i(divergenceProgram.uniforms.uVelocity, velocity.read.attach(0));
  blit(divergence);

  // clear pressure
  clearProgram.bind();
  gl.uniform1i(clearProgram.uniforms.uTexture, pressure.read.attach(0));
  gl.uniform1f(clearProgram.uniforms.value, config.PRESSURE);
  blit(pressure.write);
  pressure.swap();

  // pressure solve (Jacobi)
  pressureProgram.bind();
  gl.uniform2f(pressureProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  gl.uniform1i(pressureProgram.uniforms.uDivergence, divergence.attach(0));
  for (let i = 0; i < config.PRESSURE_ITERATIONS; i++) {
    gl.uniform1i(pressureProgram.uniforms.uPressure, pressure.read.attach(1));
    blit(pressure.write);
    pressure.swap();
  }

  // gradient subtract
  gradienSubtractProgram.bind();
  gl.uniform2f(gradienSubtractProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  gl.uniform1i(gradienSubtractProgram.uniforms.uPressure, pressure.read.attach(0));
  gl.uniform1i(gradienSubtractProgram.uniforms.uVelocity, velocity.read.attach(1));
  blit(velocity.write);
  velocity.swap();

  // advect velocity
  advectionProgram.bind();
  gl.uniform2f(advectionProgram.uniforms.texelSize, velocity.texelSizeX, velocity.texelSizeY);
  if (!ext.supportLinearFiltering) {
    gl.uniform2f(advectionProgram.uniforms.dyeTexelSize, velocity.texelSizeX, velocity.texelSizeY);
  }
  const velocityId = velocity.read.attach(0);
  gl.uniform1i(advectionProgram.uniforms.uVelocity, velocityId);
  gl.uniform1i(advectionProgram.uniforms.uSource, velocityId);
  gl.uniform1f(advectionProgram.uniforms.dt, dt);
  gl.uniform1f(advectionProgram.uniforms.dissipation, config.VELOCITY_DISSIPATION);
  blit(velocity.write);
  velocity.swap();

  // advect dye
  if (!ext.supportLinearFiltering) {
    gl.uniform2f(advectionProgram.uniforms.dyeTexelSize, dye.texelSizeX, dye.texelSizeY);
  }
  gl.uniform1i(advectionProgram.uniforms.uVelocity, velocity.read.attach(0));
  gl.uniform1i(advectionProgram.uniforms.uSource, dye.read.attach(1));
  gl.uniform1f(advectionProgram.uniforms.dissipation, config.DENSITY_DISSIPATION);
  blit(dye.write);
  dye.swap();
}

function render() {
  displayProgram.bind();
  gl.uniform2f(displayProgram.uniforms.texelSize, 1.0 / canvas.width, 1.0 / canvas.height);
  gl.uniform1i(displayProgram.uniforms.uTexture, dye.read.attach(0));
  gl.uniform1f(displayProgram.uniforms.uShading, config.SHADING ? 1.0 : 0.0);
  blit(null);
}

/* ------------------------------ punteros -------------------------------- */
const pointer = {
  down: false,
  moved: false,
  texcoordX: 0,
  texcoordY: 0,
  prevTexcoordX: 0,
  prevTexcoordY: 0,
  deltaX: 0,
  deltaY: 0,
};

function updatePointerDown(e) {
  const rect = canvas.getBoundingClientRect();
  pointer.down = true;
  pointer.moved = false;
  pointer.texcoordX = (e.clientX - rect.left) / rect.width;
  pointer.texcoordY = 1.0 - (e.clientY - rect.top) / rect.height;
  pointer.prevTexcoordX = pointer.texcoordX;
  pointer.prevTexcoordY = pointer.texcoordY;
  pointer.deltaX = 0;
  pointer.deltaY = 0;
  markInteraction();
}

function updatePointerMove(e) {
  const rect = canvas.getBoundingClientRect();
  pointer.prevTexcoordX = pointer.texcoordX;
  pointer.prevTexcoordY = pointer.texcoordY;
  pointer.texcoordX = (e.clientX - rect.left) / rect.width;
  pointer.texcoordY = 1.0 - (e.clientY - rect.top) / rect.height;
  pointer.deltaX = correctDeltaX(pointer.texcoordX - pointer.prevTexcoordX);
  pointer.deltaY = correctDeltaY(pointer.texcoordY - pointer.prevTexcoordY);
  pointer.moved = Math.abs(pointer.deltaX) > 0 || Math.abs(pointer.deltaY) > 0;
  markInteraction();
}

function updatePointerUp() {
  pointer.down = false;
}

function correctDeltaX(delta) {
  const aspectRatio = canvas.width / canvas.height;
  if (aspectRatio < 1) delta *= aspectRatio;
  return delta;
}

function correctDeltaY(delta) {
  const aspectRatio = canvas.width / canvas.height;
  if (aspectRatio > 1) delta /= aspectRatio;
  return delta;
}

function applyPointerSplat() {
  if (!pointer.down && !pointer.moved) return;
  const color = randomDyeColor();
  const forceScale = pointer.down ? 1.0 : 0.6; // arrastra con más fuerza
  splat(
    pointer.texcoordX,
    pointer.texcoordY,
    pointer.deltaX * config.SPLAT_FORCE * forceScale,
    pointer.deltaY * config.SPLAT_FORCE * forceScale,
    color
  );
}

canvas.addEventListener("pointerdown", updatePointerDown);
window.addEventListener("pointermove", updatePointerMove);
window.addEventListener("pointerup", updatePointerUp);
canvas.addEventListener("touchstart", (e) => { e.preventDefault(); updatePointerDown(e.touches[0]); }, { passive: false });
canvas.addEventListener("touchmove", (e) => { e.preventDefault(); updatePointerMove(e.touches[0]); }, { passive: false });
canvas.addEventListener("touchend", updatePointerUp);

/* --------------------------- auto-show idle ----------------------------- */
let lastInteraction = performance.now();
let autoEnabled = true;
let autoT = Math.random() * 100;

function markInteraction() {
  lastInteraction = performance.now();
}

function autoShow(dt) {
  if (!autoEnabled) return;
  if (performance.now() - lastInteraction < config.AUTO_IDLE_DELAY) return;
  autoT += dt * 0.35;

  // dos "orbis" en curvas de Lissajous que van dejando estelas de color
  const n = 2;
  for (let i = 0; i < n; i++) {
    const phase = autoT * (1 + i * 0.35) + i * 2.1;
    const x = 0.5 + 0.38 * Math.sin(phase * 1.0 + i * 1.7);
    const y = 0.5 + 0.34 * Math.sin(phase * 1.31 + i * 3.9);
    const x2 = 0.5 + 0.38 * Math.sin((phase - 0.02) * 1.0 + i * 1.7);
    const y2 = 0.5 + 0.34 * Math.sin((phase - 0.02) * 1.31 + i * 3.9);

    const color = randomDyeColor();
    splat(
      x, y,
      (x - x2) * config.SPLAT_FORCE * 1.4,
      (y - y2) * config.SPLAT_FORCE * 1.4,
      color
    );
  }
}

/* ------------------------------- UI ------------------------------------- */
const fpsEl = document.querySelector("#fps");
const swatchesEl = document.querySelector("#swatches");
const paletteNameEl = document.querySelector("#palette-name");
const btnAuto = document.querySelector("#btn-auto");

function updateSwatches() {
  const pal = PALETTES[paletteIndex];
  swatchesEl.innerHTML = "";
  pal.hues.slice(0, 4).forEach((h) => {
    const dot = document.createElement("i");
    const c = HSVtoRGB(h / 360, 0.9, 1.0);
    dot.style.background = `rgb(${(c.r * 255) | 0},${(c.g * 255) | 0},${(c.b * 255) | 0})`;
    swatchesEl.appendChild(dot);
  });
  paletteNameEl.textContent = pal.name;
}

function cyclePalette() {
  paletteIndex = (paletteIndex + 1) % PALETTES.length;
  updateSwatches();
  burst(3);
}

function burst(n = 8) {
  multipleSplats(n);
  markInteraction();
}

document.querySelector("#btn-burst").addEventListener("click", () => burst(8));
document.querySelector("#btn-palette").addEventListener("click", cyclePalette);
document.querySelector("#btn-clear").addEventListener("click", () => { clearAll(); markInteraction(); });
btnAuto.addEventListener("click", () => {
  autoEnabled = !autoEnabled;
  btnAuto.classList.toggle("active", autoEnabled);
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); burst(8); }
  if (e.key.toLowerCase() === "p") cyclePalette();
  if (e.key.toLowerCase() === "c") clearAll();
});

updateSwatches();

/* ---------------------------- frame loop -------------------------------- */
let lastTime = performance.now();
let fpsFrames = 0;
let fpsTime = 0;

function frame(now) {
  const dt = Math.min((now - lastTime) / 1000, 1 / 30);
  lastTime = now;

  // fps
  fpsFrames++;
  fpsTime += dt;
  if (fpsTime >= 0.5) {
    fpsEl.textContent = `${Math.round(fpsFrames / fpsTime)} fps`;
    fpsFrames = 0;
    fpsTime = 0;
  }

  autoShow(dt);
  applyPointerSplat();
  pointer.moved = false;

  step(dt);
  render();

  requestAnimationFrame(frame);
}

/* ------------------------------- intro ---------------------------------- */
multipleSplats(14);
requestAnimationFrame(frame);
