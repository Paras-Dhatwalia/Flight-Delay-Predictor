import { useEffect, useRef } from 'react'
import mapUrl from '../assets/north-america.json?url'
import { AIRPORTS } from '../utils/airports'
import { airport, code, distanceMiles, shortCity, zoneLabel } from '../utils/flightInfo'
import { at, decode, drawMap, routePoints, stateAt, view } from '../utils/mapRenderer'
import { riskStyle } from '../utils/risk'
import { along, angleBetween, clamp, easeOut, mix, sunPosition, toLatLon, toVector, zonedTime } from '../utils/sphere'
import { PLANE_PATH } from './Icons'

const HOME = { lat: 38.6, lon: -96.2, width: 0.82, height: 0.5 } // the lower 48, in radians
const CLOSEST = 0.085 // radians across the free area when zoomed right in, about 330 miles
const CAMERA_MS = 1500
const ROUTE_MS = 1300
const LAP_MS = 1900

const DOTS = Object.values(AIRPORTS).map(([lat, lon, traffic]) => ({ v: toVector([lat, lon]), traffic }))
const plane = typeof Path2D === 'undefined' ? null : new Path2D(PLANE_PATH)

let loadedMap
const loadMap = () => (loadedMap ??= fetch(mapUrl).then((r) => r.json()).then(decode))

function readColors() {
  const style = getComputedStyle(document.documentElement)
  const get = (name) => style.getPropertyValue(`--${name}`).trim()
  const color = (name) => {
    const value = get(name)
    return (alpha = 1) => `rgb(${value} / ${alpha})`
  }
  return {
    sea: color('map-sea'), cross: color('map-cross'), land: color('map-land'), us: color('map-us'),
    line: color('map-line'), city: color('map-city'), shade: () => color('map-shade')(get('map-dusk')),
    route: color('map-route'), casing: color('map-casing'), night: color('night'), white: color('white'),
    sky: color('sky'), sage: color('sage'), lime: color('lime'), orange: color('orange'), coral: color('coral'),
    detail: Number(get('map-detail')), border: Number(get('map-border')),
  }
}

function findRoute(origin, destination) {
  const start = airport(origin)
  const other = airport(destination)
  const end = other && other.name === start?.name ? null : other
  return {
    key: `${code(origin)}-${code(destination)}`,
    start, end,
    complete: Boolean(start && end),
    miles: distanceMiles(origin, destination),
  }
}

// Each state's time zone, going by most of its airports, as one of the flat colours
const ZONE_COLORS = [
  [/New_York|Detroit|Indianapolis|Louisville/, 'sage'],
  [/Chicago|Menominee/, 'sky'],
  [/Denver|Boise|Phoenix/, 'orange'],
  [/Los_Angeles/, 'coral'],
  [/./, 'lime'],
]
function colorZones(map) {
  const counts = {}
  for (const name of Object.keys(AIRPORTS)) {
    const { v, zone } = airport(name)
    const state = stateAt(map, v)
    if (!state) continue
    const color = ZONE_COLORS.find(([pattern]) => pattern.test(zone))[1]
    counts[state] = { ...counts[state], [color]: (counts[state]?.[color] ?? 0) + 1 }
  }
  // A state without an airport in the data takes after the nearest one
  for (const { state, centre } of map.states.items) {
    if (counts[state]) continue
    const [nearest] = Object.keys(AIRPORTS)
      .map((name) => airport(name))
      .sort((a, b) => angleBetween(a.v, centre) - angleBetween(b.v, centre))
    counts[state] = { [ZONE_COLORS.find(([pattern]) => pattern.test(nearest.zone))[1]]: 1 }
  }
  return Object.fromEntries(
    Object.entries(counts).map(([state, votes]) => [state, Object.entries(votes).sort((a, b) => b[1] - a[1])[0][0]])
  )
}

// The label that explains each of those colours: a place in open country, and an airport for its clock
const ZONE_LABELS = [
  { v: toVector([40.6, -119.2]), zone: 'America/Los_Angeles' },
  { v: toVector([42.9, -108.4]), zone: 'America/Denver' },
  { v: toVector([41.6, -96.2]), zone: 'America/Chicago' },
  { v: toVector([37.4, -81.2]), zone: 'America/New_York' },
]

const nearestTurn = (from, to) => from + ((((to - from) % 360) + 540) % 360) - 180

// Point on the raised line: the ground track, lifted sideways so that it bows upward
function lifted(ground, t) {
  const last = ground.length - 1
  const [a, b] = [ground[0], ground[last]]
  const [dx, dy] = [b.x - a.x, b.y - a.y]
  const up = dx >= 0 ? 1 : -1
  const lift = 0.2 * Math.sin(Math.PI * t) * up
  const i = clamp(t, 0, 1) * last
  const low = Math.min(Math.floor(i), last - 1)
  return {
    x: mix(ground[low].x, ground[low + 1].x, i - low) + dy * lift,
    y: mix(ground[low].y, ground[low + 1].y, i - low) - dx * lift,
  }
}

// Where to look so that the route, or the whole country, fills the free part of the page
function aim(route, stage) {
  const centre = { x: stage.x + stage.width / 2, y: stage.y + stage.height / 2 }
  const home = Math.min(stage.width / HOME.width, stage.height / HOME.height) * 0.94
  if (!route.complete) return { lat: HOME.lat, lon: HOME.lon, scale: home, ...centre }

  const [lat, lon] = toLatLon(along(route.start.v, route.end.v, 0.5))
  const unit = view({ lat, lon, scale: 1, x: 0, y: 0 })
  const ground = routePoints(route.start.v, route.end.v, unit, 24)
  const all = [...ground, ...ground.map((_, i) => lifted(ground, i / 24))]
  const range = (key) => {
    const values = all.map((p) => p[key])
    return [Math.min(...values), Math.max(...values)]
  }
  const [[x0, x1], [y0, y1]] = [range('x'), range('y')]
  // Leave room round the ends for their labels
  const room = { width: stage.width - Math.min(190, stage.width * 0.42), height: stage.height - Math.min(170, stage.height * 0.5) }
  const scale = Math.min(room.width / (x1 - x0), room.height / (y1 - y0), Math.min(stage.width, 900) / CLOSEST)
  return { lat, lon, scale, x: centre.x - ((x0 + x1) / 2) * scale, y: centre.y - ((y0 + y1) / 2) * scale }
}

export default function RouteMap({ origin, destination, departure, riskLevel, loading }) {
  const rootRef = useRef(null)
  const baseRef = useRef(null)
  const overlayRef = useRef(null)
  const sceneRef = useRef(null)

  // Set up once: two canvases (the land, and the route over it) and the draw loop
  useEffect(() => {
    const root = rootRef.current
    const [base, overlay] = [baseRef.current, overlayRef.current]
    const ctx = base.getContext('2d')
    const top = overlay.getContext('2d')
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    // The page marks the part of the map that no panel covers
    const stageOf = () => document.querySelector('[data-map-stage]') ?? root

    const scene = {
      map: null, colors: readColors(), route: findRoute('', ''), risk: null, loading: false,
      stage: null, from: null, to: null, sun: sunPosition(Date.now()),
      cameraStart: 0, routeStart: 0, lapStart: 0, frame: 0, stale: true, slow: false,
    }
    sceneRef.current = scene
    let box = { width: 0, height: 0, scale: 1 }

    const pose = (time) => {
      const t = still ? 1 : easeOut(clamp((time - scene.cameraStart) / CAMERA_MS, 0, 1))
      const { from, to } = scene
      return {
        t,
        lat: mix(from.lat, to.lat, t), lon: mix(from.lon, to.lon, t),
        scale: Math.exp(mix(Math.log(from.scale), Math.log(to.scale), t)),
        x: mix(from.x, to.x, t), y: mix(from.y, to.y, t),
      }
    }

    scene.look = () => {
      if (!scene.stage) return
      const next = aim(scene.route, scene.stage)
      const now = performance.now()
      if (!scene.to) {
        Object.assign(scene, { from: next, to: next, cameraStart: now - CAMERA_MS })
      } else {
        const from = pose(now)
        next.lon = nearestTurn(from.lon, next.lon)
        if (['lat', 'lon', 'scale', 'x', 'y'].some((k) => Math.abs(next[k] - scene.to[k]) > 0.01)) {
          Object.assign(scene, { from, to: next, cameraStart: now })
        }
      }
      scene.redraw()
    }

    const ends = () => {
      const { start, end } = scene.route
      return [
        start && { ...start, color: scene.colors.sky },
        end && { ...end, color: scene.colors.sage },
      ].filter(Boolean)
    }

    const drawBase = (seen, moving) => {
      const began = performance.now()
      ctx.setTransform(box.scale, 0, 0, box.scale, 0, 0)
      drawMap(ctx, scene.map, seen, box, scene.colors, {
        ends: ends().map((end) => ({ ...end, state: stateAt(scene.map, end.v) })),
        night: scene.sun,
        dots: DOTS,
        zones: scene.route.start || scene.route.end ? null : scene.zones,
        detail: !(moving && scene.slow), // slow machines get the fine lines once the camera rests
      })
      scene.slow = performance.now() - began > 14
    }

    const drawTag = (end, point, side) => {
      const { colors } = scene
      top.font = '600 15px "Host Grotesk", system-ui, sans-serif'
      const wide = top.measureText(end.name).width
      const city = shortCity(end.city) ?? ''
      top.font = '500 13px "Host Grotesk", system-ui, sans-serif'
      const width = wide + (city ? top.measureText(city).width + 7 : 0) + 20
      const x = clamp(point.x - width / 2, 8, box.width - width - 8)
      const y = point.y + (side === 'above' ? -46 : 18)
      top.beginPath()
      top.roundRect(x, y, width, 28, 8)
      top.fillStyle = end.color()
      top.strokeStyle = colors.night()
      top.lineWidth = 2
      top.stroke()
      top.fill()
      top.fillStyle = colors.night()
      top.textBaseline = 'middle'
      top.font = '600 15px "Host Grotesk", system-ui, sans-serif'
      top.fillText(end.name, x + 10, y + 15)
      top.font = '500 13px "Host Grotesk", system-ui, sans-serif'
      if (city) top.fillText(city, x + 17 + wide, y + 15)
    }

    const drawZone = ({ v, zone }, seen) => {
      const { colors } = scene
      const full = zoneLabel(zone, Date.now())
      const label = seen.scale > 900 ? full : full.split(' ')[0]
      const { x, y } = at(v, seen)
      top.font = '500 13px "Host Grotesk", system-ui, sans-serif'
      const width = top.measureText(label).width + 18
      top.beginPath()
      top.roundRect(x - width / 2, y - 13, width, 26, 13)
      top.fillStyle = colors.night()
      top.fill()
      top.fillStyle = colors.white()
      top.textBaseline = 'middle'
      top.fillText(label, x - width / 2 + 9, y + 1)
    }

    const drawPoint = ({ x, y }) => {
      const { colors } = scene
      const circle = (r, color) => {
        top.beginPath()
        top.arc(x, y, r, 0, 7)
        top.fillStyle = color
        top.fill()
      }
      circle(9.5, colors.night())
      circle(7.5, colors.white())
      circle(3.5, colors.night())
    }

    const drawRoute = (seen, time) => {
      const { route, colors } = scene
      const color = (scene.risk ? colors[riskStyle(scene.risk).token] : colors.route)()
      const bare = !scene.risk
      const drawn = still ? 1 : easeOut(clamp((time - scene.routeStart - 350) / ROUTE_MS, 0, 1))
      const ground = routePoints(route.start.v, route.end.v, seen)
      const [a, b] = [ground[0], ground[64]]
      const length = Math.hypot(a.x - b.x, a.y - b.y)

      const line = (points) => {
        top.beginPath()
        points.forEach((p, i) => (i ? top.lineTo(p.x, p.y) : top.moveTo(p.x, p.y)))
        top.stroke()
      }
      // The shortest path along the ground, which the miles are measured on
      top.lineCap = 'butt'
      top.setLineDash([5, 5])
      top.lineWidth = 4
      top.strokeStyle = colors.us(0.8)
      line(ground)
      top.lineWidth = 1.75
      top.strokeStyle = colors.line(0.75)
      line(ground)
      top.setLineDash([])

      const arc = Array.from({ length: 81 }, (_, i) => lifted(ground, (i / 80) * drawn))
      top.lineCap = 'round'
      top.lineJoin = 'round'
      if (!bare) {
        top.lineWidth = 9
        top.strokeStyle = colors.casing()
        line(arc)
      }
      top.lineWidth = bare ? 3.5 : 5
      top.strokeStyle = color
      line(arc)

      if (length > 150 && drawn === 1) {
        const middle = ground[32]
        const label = `${route.miles.toLocaleString('en-US')} mi`
        top.font = '600 13px "Host Grotesk", system-ui, sans-serif'
        const width = top.measureText(label).width + 16
        top.beginPath()
        top.roundRect(middle.x - width / 2, middle.y - 12, width, 24, 12)
        top.fillStyle = colors.night()
        top.fill()
        top.fillStyle = colors.white()
        top.textBaseline = 'middle'
        top.fillText(label, middle.x - width / 2 + 8, middle.y + 1)
      }

      const flat = Math.abs(a.x - b.x) > 150
      const under = (p, q) => (flat ? 'below' : p.y > q.y ? 'below' : 'above')
      drawPoint(a)
      drawPoint(b)
      const [from, to] = ends()
      drawTag(from, a, under(a, b))
      drawTag(to, b, under(b, a))

      // The plane laps the route while a prediction is loading, then rests halfway
      const lapping = scene.loading && !still
      if (length > 80) {
        const t = lapping ? ((time - scene.lapStart) % LAP_MS) / LAP_MS : drawn * 0.5
        const here = lifted(ground, t)
        const ahead = lifted(ground, Math.min(t + 0.01, 1))
        const behind = lifted(ground, Math.max(t - 0.01, 0))
        const size = clamp(length / 150, 1.35, 2.1)
        top.save()
        top.translate(here.x, here.y)
        top.rotate(Math.atan2(ahead.y - behind.y, ahead.x - behind.x) + Math.PI / 2)
        top.scale(size, size)
        top.translate(-11.5, -12)
        top.lineJoin = 'round'
        top.lineWidth = 3.4
        top.strokeStyle = colors.night()
        top.stroke(plane)
        top.fillStyle = scene.risk ? color : colors.white()
        top.fill(plane)
        top.restore()
      }
      return drawn < 1 || lapping
    }

    const draw = (time) => {
      scene.frame = 0
      if (!scene.map || !scene.to || !box.width) return
      const p = pose(time)
      const seen = view(p)
      const moving = p.t < 1
      if (moving || scene.stale) drawBase(seen, moving)
      scene.stale = moving

      top.setTransform(box.scale, 0, 0, box.scale, 0, 0)
      top.clearRect(0, 0, box.width, box.height)
      let busy = false
      if (scene.route.complete) {
        busy = drawRoute(seen, time)
      } else {
        if (!ends().length) ZONE_LABELS.forEach((label) => drawZone(label, seen))
        for (const end of ends()) {
          const point = at(end.v, seen)
          drawPoint(point)
          drawTag(end, point, 'below')
        }
      }
      if (moving || busy) scene.wake()
    }

    scene.wake = () => {
      if (!scene.frame) scene.frame = requestAnimationFrame(draw)
    }
    scene.redraw = () => {
      scene.stale = true
      scene.wake()
    }

    const measure = () => {
      const outer = root.getBoundingClientRect()
      const inner = stageOf().getBoundingClientRect()
      const scale = Math.min(window.devicePixelRatio || 1, 2)
      box = { width: outer.width, height: outer.height, scale }
      for (const canvas of [base, overlay]) {
        const [w, h] = [Math.round(outer.width * scale), Math.round(outer.height * scale)]
        if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h })
      }
      scene.stage = { x: inner.left - outer.left, y: inner.top - outer.top, width: inner.width, height: inner.height }
      scene.look()
    }

    const sizes = new ResizeObserver(measure)
    sizes.observe(root)
    if (stageOf() !== root) sizes.observe(stageOf())
    const theme = new MutationObserver(() => {
      scene.colors = readColors()
      scene.redraw()
    })
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })

    let gone = false
    loadMap().then((map) => {
      if (gone) return
      scene.map = map
      scene.zones = colorZones(map)
      scene.routeStart = performance.now()
      scene.redraw()
    }).catch(() => {}) // without the outlines the page still works
    document.fonts?.load('600 15px "Host Grotesk"').then(() => scene.wake())

    return () => {
      gone = true
      sizes.disconnect()
      theme.disconnect()
      cancelAnimationFrame(scene.frame)
      scene.wake = () => {}
    }
  }, [])

  useEffect(() => {
    const scene = sceneRef.current
    const route = findRoute(origin, destination)
    if (route.key !== scene.route.key) scene.routeStart = performance.now()
    scene.route = route
    const when = departure && zonedTime(departure, airport(origin)?.zone ?? 'America/New_York')
    scene.sun = sunPosition(when || Date.now())
    if (scene.stage) scene.look()
  }, [origin, destination, departure])

  useEffect(() => {
    const scene = sceneRef.current
    if (loading && !scene.loading) scene.lapStart = performance.now()
    scene.loading = loading
    scene.risk = riskLevel
    scene.wake()
  }, [riskLevel, loading])

  return (
    <div ref={rootRef} data-feature="map" className="absolute inset-0 overflow-hidden bg-[rgb(var(--map-sea))]" aria-hidden="true">
      <canvas ref={baseRef} className="absolute inset-0 h-full w-full" />
      <canvas ref={overlayRef} className="absolute inset-0 h-full w-full" />
    </div>
  )
}
