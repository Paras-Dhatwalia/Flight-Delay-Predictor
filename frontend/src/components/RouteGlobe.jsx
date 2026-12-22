import { useEffect, useRef } from 'react'
import dayUrl from '../assets/earth-day.webp'
import nightUrl from '../assets/earth-night.webp'
import daySmallUrl from '../assets/earth-day-small.webp'
import nightSmallUrl from '../assets/earth-night-small.webp'
import { AIRPORTS, TIME_ZONES } from '../utils/airports'
import { createEarth } from '../utils/earthRenderer'
import { along, angleBetween, clamp, easeOut, mix, project, sunPosition, toLatLon, toVector, zonedTime } from '../utils/sphere'
import { PLANE_PATH } from './Icons'

// The sky behind the globe is dark in both themes, so these don't change with it
const RISK_LINE = { Low: '#4cc38a', Medium: '#f0b429', High: '#ff7a70' }
const INK = '#f2f5fb'
const OUTLINE = 'rgba(5, 8, 16, 0.75)'

const HOME = { lat: 38, lon: -96 }
const TILT = 28 // looking at the route from the south puts the horizon above it
const CAMERA_MS = 1400
const ROUTE_MS = 1600
const LAP_MS = 1800

const AIRPORT_DOTS = Object.values(AIRPORTS).map(([lat, lon, traffic]) => ({ v: toVector([lat, lon]), traffic }))

const code = (value) => value.trim().toUpperCase()

function findRoute(origin, destination) {
  const [from, to] = [code(origin), code(destination)]
  const point = (name) => AIRPORTS[name] && { name, v: toVector(AIRPORTS[name]) }
  const start = point(from)
  const end = from === to ? null : point(to)
  return { key: `${from}-${to}`, start, end, complete: Boolean(start && end) }
}

// Zoom so the route fills the stage, within what the photos can stand
function aim(route) {
  if (!route.complete) return { lat: HOME.lat - TILT, lon: HOME.lon, zoom: 1.2, focus: HOME.lat }
  const [lat, lon] = toLatLon(along(route.start.v, route.end.v, 0.5))
  const width = 2 * Math.sin(angleBetween(route.start.v, route.end.v) / 2)
  return { lat: clamp(lat - TILT, -10, 40), lon, zoom: clamp(0.72 / width, 0.85, 1.9), focus: lat }
}

const nearestTurn = (from, to) => from + ((((to - from) % 360) + 540) % 360) - 180

const plane = typeof Path2D === 'undefined' ? null : new Path2D(PLANE_PATH)

export default function RouteGlobe({ stageRef, origin, destination, departure, riskLevel, loading }) {
  const earthRef = useRef(null)
  const overlayRef = useRef(null)
  const sceneRef = useRef(null)

  // Set up once: canvases, photos and the draw loop
  useEffect(() => {
    const canvas = earthRef.current
    const overlay = overlayRef.current
    const ctx = overlay.getContext('2d')
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const small = window.innerWidth < 768
    const now = performance.now()

    const scene = {
      route: findRoute('', ''), risk: null, loading: false,
      from: { ...aim(findRoute('', '')), lon: HOME.lon + (still ? 0 : 35), sun: sunPosition(Date.now()) },
      to: { ...aim(findRoute('', '')), sun: sunPosition(Date.now()) },
      cameraStart: now, routeStart: now, lapStart: 0, readyAt: null, frame: 0, still,
    }
    sceneRef.current = scene

    const earth = createEarth(
      canvas,
      small ? { day: daySmallUrl, night: nightSmallUrl } : { day: dayUrl, night: nightUrl },
      () => { scene.readyAt = performance.now(); scene.wake() },
    )

    let box = { width: 0, height: 0, scale: 1, stage: null }
    const measure = () => {
      const outer = canvas.parentElement.getBoundingClientRect()
      const inner = stageRef.current.getBoundingClientRect()
      const scale = Math.min(window.devicePixelRatio || 1, 2)
      box = {
        width: outer.width, height: outer.height, scale,
        stage: { x: inner.left - outer.left, y: inner.top - outer.top, width: inner.width, height: inner.height },
      }
      for (const c of [canvas, overlay]) {
        c.width = Math.round(outer.width * scale)
        c.height = Math.round(outer.height * scale)
      }
      scene.wake()
    }

    const pose = (time) => {
      const t = still ? 1 : easeOut(clamp((time - scene.cameraStart) / CAMERA_MS, 0, 1))
      const { from, to } = scene
      return {
        t,
        lat: mix(from.lat, to.lat, t), lon: mix(from.lon, to.lon, t),
        zoom: mix(from.zoom, to.zoom, t), focus: mix(from.focus, to.focus, t),
        sun: { lat: mix(from.sun.lat, to.sun.lat, t), lon: mix(from.sun.lon, to.sun.lon, t) },
      }
    }
    scene.pose = pose

    const drawLabel = (point, at, above) => {
      ctx.beginPath()
      ctx.arc(at.x, at.y, 8, 0, 7)
      ctx.fillStyle = 'rgba(242, 245, 251, 0.25)'
      ctx.fill()
      ctx.beginPath()
      ctx.arc(at.x, at.y, 4, 0, 7)
      ctx.fillStyle = INK
      ctx.fill()
      ctx.font = '16px "B612 Mono", monospace'
      ctx.textAlign = 'center'
      ctx.lineWidth = 5
      ctx.lineJoin = 'round'
      ctx.strokeStyle = OUTLINE
      const y = at.y + (above ? -16 : 28)
      ctx.strokeText(point.name, at.x, y)
      ctx.fillText(point.name, at.x, y)
    }

    const draw = (time) => {
      scene.frame = 0
      const { stage, scale, width, height } = box
      if (!stage) return
      const p = pose(time)
      const radius = Math.min(stage.width, stage.height * 1.5) * 0.86 * p.zoom
      const camera = {
        lat: p.lat, lon: p.lon, radius,
        x: stage.x + stage.width / 2,
        y: stage.y + stage.height * 0.62 + radius * Math.sin(((p.focus - p.lat) * Math.PI) / 180),
      }
      const ready = scene.readyAt === null ? 0 : still ? 1 : clamp((time - scene.readyAt) / 600, 0, 1)
      earth?.draw(camera, p.sun, ready, scale)

      ctx.setTransform(scale, 0, 0, scale, 0, 0)
      ctx.clearRect(0, 0, width, height)
      if (!earth) {
        ctx.beginPath()
        ctx.arc(camera.x, camera.y, radius, 0, 7)
        ctx.fillStyle = '#12233f'
        ctx.fill()
      }

      ctx.fillStyle = 'rgba(214, 228, 255, 0.6)'
      for (const { v, traffic } of AIRPORT_DOTS) {
        const at = project(v, camera)
        if (at.depth < 0.08) continue
        ctx.beginPath()
        ctx.arc(at.x, at.y, 0.7 + traffic * 2.1, 0, 7)
        ctx.fill()
      }

      const { start, end, complete } = scene.route
      let flying = false
      if (complete) {
        const drawn = still ? 1 : easeOut(clamp((time - scene.routeStart - 250) / ROUTE_MS, 0, 1))
        flying = drawn < 1 || (scene.loading && !still)
        const lift = angleBetween(start.v, end.v) * 0.2
        const pointAt = (t) => {
          const height = 1 + lift * Math.sin(Math.PI * t)
          return project(along(start.v, end.v, t).map((n) => n * height), camera)
        }
        const line = Array.from({ length: 65 }, (_, i) => pointAt((i / 64) * drawn))
        const trace = () => {
          ctx.beginPath()
          line.forEach((at, i) => (i ? ctx.lineTo(at.x, at.y) : ctx.moveTo(at.x, at.y)))
          ctx.stroke()
        }
        const color = RISK_LINE[scene.risk] || INK
        ctx.lineCap = 'round'
        ctx.lineJoin = 'round'
        ctx.lineWidth = 6
        ctx.strokeStyle = 'rgba(5, 8, 16, 0.45)'
        trace()
        ctx.lineWidth = 2.5
        ctx.strokeStyle = color
        trace()

        // The plane laps the route while a prediction is loading, then rests halfway
        const t = scene.loading && !still ? ((time - scene.lapStart) % LAP_MS) / LAP_MS : drawn * 0.5
        const at = pointAt(t)
        const ahead = pointAt(Math.min(t + 0.01, 1))
        const behind = pointAt(Math.max(t - 0.01, 0))
        const [first, last] = [pointAt(0), pointAt(1)]
        const roomy = Math.hypot(first.x - last.x, first.y - last.y) > 56
        if (roomy) {
          ctx.save()
          ctx.translate(at.x, at.y)
          ctx.rotate(Math.atan2(ahead.y - behind.y, ahead.x - behind.x) + Math.PI / 2)
          ctx.scale(1.25, 1.25)
          ctx.translate(-11.5, -12)
          ctx.lineWidth = 3
          ctx.strokeStyle = OUTLINE
          ctx.stroke(plane)
          ctx.fillStyle = color
          ctx.fill(plane)
          ctx.restore()
        }
      }

      const a = start && project(start.v, camera)
      const b = end && project(end.v, camera)
      // Codes sit below their airport, except where the line or the other code is there
      const close = a && b && Math.abs(a.x - b.x) < Math.max(56, Math.abs(a.y - b.y))
      if (a?.depth > 0) drawLabel(start, a, close && a.y < b.y)
      if (b?.depth > 0) drawLabel(end, b, close && b.y <= a.y)

      if (p.t < 1 || flying || (ready > 0 && ready < 1)) scene.wake()
    }

    scene.wake = () => {
      if (!scene.frame) scene.frame = requestAnimationFrame(draw)
    }

    const observer = new ResizeObserver(measure)
    observer.observe(canvas.parentElement)
    observer.observe(stageRef.current)
    measure()
    document.fonts?.load('16px "B612 Mono"').then(() => scene.wake())

    return () => {
      observer.disconnect()
      cancelAnimationFrame(scene.frame)
      scene.wake = () => {}
    }
  }, [stageRef])

  // New route or time: glide there from wherever the globe is now
  const zone = TIME_ZONES[AIRPORTS[code(origin)]?.[3]]
  useEffect(() => {
    const scene = sceneRef.current
    const time = performance.now()
    const route = findRoute(origin, destination)
    const when = (departure && zonedTime(departure, zone || 'America/New_York')) || Date.now()
    const from = scene.pose(time)
    const to = { ...aim(route), sun: sunPosition(when) }
    to.lon = nearestTurn(from.lon, to.lon)
    to.sun.lon = nearestTurn(from.sun.lon, to.sun.lon)

    const moved = ['lat', 'lon', 'zoom'].some((k) => Math.abs(to[k] - scene.to[k]) > 0.01) ||
      Math.abs(to.sun.lon - scene.to.sun.lon) > 1 || Math.abs(to.sun.lat - scene.to.sun.lat) > 0.5
    if (moved) Object.assign(scene, { from, to, cameraStart: time })
    if (route.key !== scene.route.key) scene.routeStart = time
    scene.route = route
    scene.wake()
  }, [origin, destination, departure, zone])

  useEffect(() => {
    const scene = sceneRef.current
    if (loading && !scene.loading) scene.lapStart = performance.now()
    scene.loading = loading
    scene.risk = riskLevel
    scene.wake()
  }, [riskLevel, loading])

  return (
    <div className="absolute inset-0 overflow-hidden" aria-hidden="true">
      <canvas ref={earthRef} className="absolute inset-0 h-full w-full" />
      {/* Keeps the header readable over daylit snow */}
      <div className="absolute inset-x-0 top-0 h-36 bg-gradient-to-b from-band/85 to-transparent" />
      <canvas ref={overlayRef} className="absolute inset-0 h-full w-full" />
    </div>
  )
}
