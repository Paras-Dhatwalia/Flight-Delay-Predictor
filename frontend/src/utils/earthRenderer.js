// Photos in src/assets: NASA Blue Marble (day) and Black Marble (night), as packaged in
// the MIT-licensed three-globe project

const VERTEX = 'attribute vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }'

// Draws the sphere per pixel: daylight photo on the sunny side, city lights on the dark side
const FRAGMENT = `
precision highp float;
uniform vec2 size;
uniform vec3 globe;   // centre x, centre y, radius, in pixels
uniform vec2 view;    // latitude, longitude, in radians
uniform vec2 sun;
uniform float ready;
uniform sampler2D day;
uniform sampler2D night;
const float PI = 3.14159265;

float hash(vec2 v) { return fract(sin(dot(v, vec2(127.1, 311.7))) * 43758.5453); }

void main() {
  vec2 px = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
  vec2 q = vec2(px.x - globe.x, globe.y - px.y) / globe.z;
  float r = length(q);
  vec3 space = vec3(0.020, 0.031, 0.063);

  // Sunlit air just above the edge of the planet
  float rim = exp(-max(r - 1.0, 0.0) * 16.0);
  vec3 color = space + vec3(0.13, 0.30, 0.62) * rim * 0.75;
  vec2 cell = floor(px / 2.0);
  color += vec3(0.75, 0.82, 1.0) * step(0.9975, hash(cell)) * pow(hash(cell + 7.0), 2.0) * 0.7 * (1.0 - rim);

  float edge = 1.5 / globe.z;
  if (r < 1.0 + edge) {
    float z = sqrt(max(1.0 - r * r, 0.0));
    float sinLat = clamp(q.y * cos(view.x) + z * sin(view.x), -1.0, 1.0);
    float lat = asin(sinLat);
    float lon = view.y + atan(q.x, z * cos(view.x) - q.y * sin(view.x));
    vec2 uv = vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);

    float light = sinLat * sin(sun.x) + cos(lat) * cos(sun.x) * cos(lon - sun.y);
    float daylight = smoothstep(-0.12, 0.22, light);

    vec3 dayColor = texture2D(day, uv).rgb;
    dayColor = pow(dayColor, vec3(0.86)) * (0.55 + 0.6 * clamp(light * 1.6, 0.0, 1.0));
    vec3 nightColor = texture2D(night, uv).rgb;
    float city = smoothstep(0.10, 0.62, nightColor.r);
    vec3 lights = vec3(1.0, 0.78, 0.48) * city * 1.25;
    float glow = dot(nightColor, vec3(0.2, 0.4, 0.4));
    vec3 dark = glow * vec3(0.34, 0.50, 0.78) / (1.0 + 2.2 * glow) + vec3(0.012, 0.022, 0.045);

    vec3 surface = mix(dark + lights, dayColor, daylight);
    surface = mix(vec3(0.05, 0.09, 0.17), surface, ready);
    // Haze thickens where we look through more air
    float haze = pow(1.0 - z, 3.0);
    surface = mix(surface, vec3(0.30, 0.52, 0.88), haze * (0.45 + 0.35 * daylight));
    color = mix(surface, color, smoothstep(1.0 - edge, 1.0 + edge, r));
  }
  gl_FragColor = vec4(color, 1.0);
}`

function compile(gl, type, source) {
  const shader = gl.createShader(type)
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  return shader
}

function loadTexture(gl, unit, url) {
  return new Promise((resolve) => {
    const image = new Image()
    image.onload = () => {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      resolve(true)
    }
    image.onerror = () => resolve(false)
    image.src = url
  })
}

// Returns null when the browser has no WebGL; the caller then draws a plain sphere
export function createEarth(canvas, urls, onReady) {
  const gl = canvas.getContext('webgl', { antialias: false, alpha: false })
  if (!gl) return null

  const program = gl.createProgram()
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX))
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT))
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null
  gl.useProgram(program)

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  gl.enableVertexAttribArray(0)
  gl.bindAttribLocation(program, 0, 'p')
  gl.vertexAttribPointer(gl.getAttribLocation(program, 'p'), 2, gl.FLOAT, false, 0, 0)

  const at = (name) => gl.getUniformLocation(program, name)
  const where = {
    size: at('size'), globe: at('globe'), view: at('view'), sun: at('sun'), ready: at('ready'),
  }
  gl.uniform1i(at('day'), 0)
  gl.uniform1i(at('night'), 1)

  Promise.all([loadTexture(gl, 0, urls.day), loadTexture(gl, 1, urls.night)]).then((loaded) => {
    if (loaded.every(Boolean)) onReady()
  })

  const rad = Math.PI / 180
  return {
    draw(camera, sun, ready, scale) {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.uniform2f(where.size, canvas.width, canvas.height)
      gl.uniform3f(where.globe, camera.x * scale, camera.y * scale, camera.radius * scale)
      gl.uniform2f(where.view, camera.lat * rad, camera.lon * rad)
      gl.uniform2f(where.sun, sun.lat * rad, sun.lon * rad)
      gl.uniform1f(where.ready, ready)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}
