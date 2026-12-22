const RAD = Math.PI / 180

export const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi)
export const mix = (a, b, t) => a + (b - a) * t
export const easeOut = (t) => 1 - (1 - t) ** 4

export const toVector = ([lat, lon]) => [
  Math.cos(lat * RAD) * Math.cos(lon * RAD),
  Math.cos(lat * RAD) * Math.sin(lon * RAD),
  Math.sin(lat * RAD),
]

export const toLatLon = ([x, y, z]) => [Math.asin(clamp(z, -1, 1)) / RAD, Math.atan2(y, x) / RAD]

export const angleBetween = (a, b) => Math.acos(clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1))

// Point at fraction t of the great circle between two unit vectors
export function along(a, b, t) {
  const angle = angleBetween(a, b)
  if (angle < 1e-6) return a
  const wa = Math.sin((1 - t) * angle) / Math.sin(angle)
  const wb = Math.sin(t * angle) / Math.sin(angle)
  return a.map((v, i) => v * wa + b[i] * wb)
}

// Orthographic view from above (camera.lat, camera.lon); depth > 0 faces the viewer
export function project([x, y, z], camera) {
  const lat = camera.lat * RAD
  const lon = camera.lon * RAD
  const forward = x * Math.cos(lon) + y * Math.sin(lon)
  const right = -x * Math.sin(lon) + y * Math.cos(lon)
  const up = z * Math.cos(lat) - forward * Math.sin(lat)
  return {
    x: camera.x + camera.radius * right,
    y: camera.y - camera.radius * up,
    depth: z * Math.sin(lat) + forward * Math.cos(lat),
  }
}

// A local "YYYY-MM-DDTHH:mm" time in an IANA zone, as a UTC timestamp
export function zonedTime(local, timeZone) {
  const asUtc = Date.parse(`${local}Z`)
  if (Number.isNaN(asUtc)) return null
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone, hourCycle: 'h23', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
  }).formatToParts(asUtc)
  const get = (type) => Number(parts.find((p) => p.type === type).value)
  const shown = Date.UTC(get('year'), get('month') - 1, get('day'), get('hour'), get('minute'))
  return asUtc - (shown - asUtc)
}

// Where the sun is directly overhead, to within a few degrees
export function sunPosition(time) {
  const date = new Date(time)
  const day = (time - Date.UTC(date.getUTCFullYear(), 0, 1)) / 86400000
  const hours = date.getUTCHours() + date.getUTCMinutes() / 60
  return { lat: -23.44 * Math.cos((2 * Math.PI * (day + 10)) / 365.25), lon: 15 * (12 - hours) }
}
