const token = (name) => `rgb(var(--${name}) / <alpha-value>)`

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      // Values live in src/index.css, one set for light and one for dark
      colors: {
        page: token('page'),
        card: token('card'),
        raised: token('raised'),
        ink: { DEFAULT: token('ink'), 2: token('ink-2'), 3: token('ink-3') },
        band: { DEFAULT: token('band'), land: token('band-land'), ink: token('band-ink'), dot: token('band-dot') },
        accent: { DEFAULT: token('accent'), strong: token('accent-strong') },
        up: token('up'),
        down: token('down'),
        risk: { low: token('risk-low'), medium: token('risk-medium'), high: token('risk-high') },
      },
      fontFamily: {
        sans: ['B612', 'system-ui', 'sans-serif'],
        mono: ['"B612 Mono"', 'ui-monospace', 'monospace'],
      },
      transitionTimingFunction: { out: 'cubic-bezier(0.22, 1, 0.36, 1)' },
      animation: {
        rise: 'rise 0.4s cubic-bezier(0.22, 1, 0.36, 1)',
        route: 'route 0.7s cubic-bezier(0.22, 1, 0.36, 1)',
      },
      keyframes: {
        rise: { from: { transform: 'translateY(8px)', opacity: '0' }, to: { transform: 'none', opacity: '1' } },
        route: { from: { strokeDashoffset: '1' }, to: { strokeDashoffset: '0' } },
      },
    },
  },
  plugins: [],
}
