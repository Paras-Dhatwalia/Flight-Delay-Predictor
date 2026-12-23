import { along, angleBetween, clamp, toLatLon, toVector } from './sphere'

// Draws North America from outlines on an equal-area projection centred on the camera.
// camera: { lat, lon, scale (pixels per radian), x, y (where that point sits) }
const RAD = Math.PI / 180

// Lines are stored as steps from the previous point, in whole units of 1/scale degrees
function toLayer(lines, unit) {
  const total = lines.reduce((n, line) => n + line.length / 2, 0)
  const points = new Float32Array(total * 3)
  const items = []
  let at = 0
  for (const line of lines) {
    const start = at
    let [lon, lat] = [0, 0]
    const sum = [0, 0, 0]
    for (let i = 0; i < line.length; i += 2) {
      lon += line[i]
      lat += line[i + 1]
      const v = toVector([lat / unit, lon / unit])
      points.set(v, at * 3)
      v.forEach((n, k) => { sum[k] += n })
      at += 1
    }
    const length = Math.hypot(...sum) || 1
    const centre = sum.map((n) => n / length)
    let reach = 0
    for (let i = start; i < at; i++) {
      const dot = points[i * 3] * centre[0] + points[i * 3 + 1] * centre[1] + points[i * 3 + 2] * centre[2]
      reach = Math.max(reach, Math.acos(clamp(dot, -1, 1)))
    }
    items.push({ start, end: at, centre, reach })
  }
  return { points, items }
}

export function decode(data) {
  const names = Object.keys(data.states)
  const rings = []
  const stateOf = []
  for (const name of names) {
    for (const ring of data.states[name]) {
      rings.push(ring)
      stateOf.push(name)
    }
  }
  const states = toLayer(rings, 50)
  states.items.forEach((item, i) => { item.state = stateOf[i] })
  const lakes = toLayer(data.lakes, 50)
  // The Great Lakes sit under the states, whose outlines already follow the shore
  const isGreat = (item) => item.reach > 0.018 && item.centre[2] > 0.65 && item.centre[2] < 0.76
  return {
    states,
    borders: toLayer(data.borders, 50),
    counties: toLayer(data.counties, 50),
    land: toLayer(data.land, 20),
    greatLakes: { ...lakes, items: lakes.items.filter(isGreat) },
    lakes: { ...lakes, items: lakes.items.filter((i) => !isGreat(i)) },
    rivers: toLayer(data.rivers, 50),
    cities: toLayer(data.cities, 100),
  }
}

// Which state a position is in, by counting the outline edges to one side of it
export function stateAt(map, v) {
  const [lat, lon] = toLatLon(v)
  const inside = {}
  for (const { start, end, state } of map.states.items) {
    const { points } = map.states
    const corner = (i) => toLatLon([points[i * 3], points[i * 3 + 1], points[i * 3 + 2]])
    let previous = corner(end - 1)
    for (let i = start; i < end; i++) {
      const here = corner(i)
      if (here[0] > lat !== previous[0] > lat &&
        lon < ((previous[1] - here[1]) * (lat - here[0])) / (previous[0] - here[0]) + here[1]) {
        inside[state] = !inside[state]
      }
      previous = here
    }
  }
  return Object.keys(inside).find((state) => inside[state]) ?? null
}

export function view(camera) {
  const [sinLat, cosLat] = [Math.sin(camera.lat * RAD), Math.cos(camera.lat * RAD)]
  const [sinLon, cosLon] = [Math.sin(camera.lon * RAD), Math.cos(camera.lon * RAD)]
  const { scale, x: cx, y: cy } = camera
  const project = (x, y, z, out) => {
    const forward = x * cosLon + y * sinLon
    const depth = z * sinLat + forward * cosLat
    const k = scale * Math.sqrt(2 / Math.max(1 + depth, 0.02))
    out[0] = cx + k * (y * cosLon - x * sinLon)
    out[1] = cy - k * (z * cosLat - forward * sinLat)
    return depth
  }
  return { ...camera, project, centre: toVector([camera.lat, camera.lon]) }
}

export function at(v, seen) {
  const out = [0, 0]
  seen.project(v[0], v[1], v[2], out)
  return { x: out[0], y: out[1] }
}

export const routePoints = (from, to, seen, steps = 64) =>
  Array.from({ length: steps + 1 }, (_, i) => at(along(from, to, i / steps), seen))

export function drawMap(ctx, map, seen, { width, height }, colors, options) {
  const { ends, night, dots, detail, zones } = options
  const out = [0, 0]
  const diagonal = Math.hypot(Math.max(seen.x, width - seen.x), Math.max(seen.y, height - seen.y))
  const horizon = Math.min(2 * Math.asin(Math.min(diagonal / seen.scale / 2, 1)), Math.PI)

  const trace = ({ points, items }, { closed, only } = {}) => {
    ctx.beginPath()
    for (const item of items) {
      if (only && item.state !== only) continue
      if (angleBetween(item.centre, seen.centre) - item.reach > horizon) continue
      if (item.reach * seen.scale < 0.6) continue
      for (let i = item.start; i < item.end; i++) {
        seen.project(points[i * 3], points[i * 3 + 1], points[i * 3 + 2], out)
        if (i === item.start) ctx.moveTo(out[0], out[1])
        else ctx.lineTo(out[0], out[1])
      }
      if (closed) ctx.closePath()
    }
  }
  const fill = (layer, color, only) => {
    trace(layer, { closed: true, only })
    ctx.fillStyle = color
    ctx.fill()
  }
  const stroke = (layer, color, size, options) => {
    trace(layer, options)
    ctx.strokeStyle = color
    ctx.lineWidth = size
    ctx.stroke()
  }

  ctx.lineJoin = 'round'
  ctx.lineCap = 'butt'
  ctx.fillStyle = colors.sea()
  ctx.fillRect(0, 0, width, height)

  // A cross at every whole step of latitude and longitude, closer together the closer we are
  const perDegree = seen.scale * RAD
  const step = [0.25, 0.5, 1, 2, 5, 10].find((s) => s * perDegree >= 15) ?? 10
  const reach = Math.min((diagonal / perDegree) * 1.6, 80)
  ctx.beginPath()
  const snap = (n) => Math.round(n / step) * step
  for (let lat = snap(Math.max(seen.lat - reach, -80)); lat <= Math.min(seen.lat + reach, 80); lat += step) {
    for (let lon = snap(seen.lon - reach); lon <= seen.lon + reach; lon += step) {
      const { x, y } = at(toVector([lat, lon]), seen)
      if (x < -4 || y < -4 || x > width + 4 || y > height + 4) continue
      ctx.moveTo(x - 2.5, y)
      ctx.lineTo(x + 2.5, y)
      ctx.moveTo(x, y - 2.5)
      ctx.lineTo(x, y + 2.5)
    }
  }
  ctx.strokeStyle = colors.cross()
  ctx.lineWidth = 1
  ctx.stroke()

  fill(map.land, colors.land())
  fill(map.greatLakes, colors.sea())
  fill(map.states, colors.us())
  if (detail) {
    fill(map.cities, colors.city(colors.detail * 1.1))
    stroke(map.counties, colors.line(colors.detail), 0.75)
    stroke(map.rivers, colors.sea(0.8), clamp(perDegree / 40, 0.5, 1.6))
  }
  fill(map.lakes, colors.sea())

  drawNight()

  // The two states at the ends of the route, each in its airport's colour
  const paintState = (state, color, side) => {
    ctx.save()
    trace(map.states, { closed: true, only: state })
    ctx.clip()
    if (side) {
      ctx.beginPath()
      side.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
      ctx.clip()
    }
    ctx.fillStyle = color
    ctx.fillRect(0, 0, width, height)
    if (detail) {
      fill(map.cities, colors.night(0.12))
      stroke(map.counties, colors.night(0.22), 0.75)
      fill(map.lakes, colors.night(0.18))
    }
    ctx.restore()
  }
  // With no airport chosen yet, every state wears the colour of its time zone
  if (zones) Object.entries(zones).forEach(([state, color]) => paintState(state, colors[color]()))
  const painted = ends.filter((end) => end.state)
  painted.forEach(({ state, color, v }, i) => {
    const other = painted[1 - i]
    if (other?.state !== state) return paintState(state, color())
    // Both ends in one state: each colour takes the half nearer its airport
    const [a, b] = [at(v, seen), at(other.v, seen)]
    const [mx, my] = [(a.x + b.x) / 2, (a.y + b.y) / 2]
    const length = Math.hypot(a.x - b.x, a.y - b.y) || 1
    const [ux, uy] = [(a.x - b.x) / length, (a.y - b.y) / length]
    const far = 4000
    paintState(state, color(), [
      [mx - uy * far, my + ux * far], [mx + uy * far, my - ux * far],
      [mx + (uy + ux) * far, my + (uy - ux) * far], [mx + (ux - uy) * far, my + (uy + ux) * far],
    ])
  })

  stroke(map.states, colors.line(colors.border * 0.6), 0.75, { closed: true })
  stroke(map.borders, zones ? colors.night() : colors.line(colors.border), 1)
  painted.forEach(({ state }) => stroke(map.states, colors.night(), 1.5, { closed: true, only: state }))

  // Every airport in the data, sized by its traffic
  ctx.fillStyle = zones ? colors.night(0.85) : colors.line(0.62)
  for (const { v, traffic } of dots) {
    const { x, y } = at(v, seen)
    if (x < -4 || y < -4 || x > width + 4 || y > height + 4) continue
    ctx.beginPath()
    ctx.arc(x, y, 0.8 + traffic * 2, 0, 7)
    ctx.fill()
  }

  // Night at departure time: dusk in three flat steps, then dark
  function drawNight() {
    const dark = toVector([-night.lat, night.lon + 180])
    const behind = seen.centre.map((n) => -n)
    for (const depth of [0, 6, 12, 18]) {
      const size = (90 - depth) * RAD
      ctx.beginPath()
      if (angleBetween(behind, dark) < size) ctx.rect(0, 0, width, height)
      const east = Math.hypot(dark[0], dark[1]) || 1
      const u = [-dark[1] / east, dark[0] / east, 0]
      const w = [dark[1] * u[2] - dark[2] * u[1], dark[2] * u[0] - dark[0] * u[2], dark[0] * u[1] - dark[1] * u[0]]
      for (let i = 0; i <= 180; i++) {
        const turn = i * 2 * RAD
        const p = dark.map((n, k) => n * Math.cos(size) + Math.sin(size) * (u[k] * Math.cos(turn) + w[k] * Math.sin(turn)))
        seen.project(p[0], p[1], p[2], out)
        if (i) ctx.lineTo(out[0], out[1])
        else ctx.moveTo(out[0], out[1])
      }
      ctx.closePath()
      ctx.fillStyle = colors.shade()
      ctx.fill('evenodd')
    }
  }
}
