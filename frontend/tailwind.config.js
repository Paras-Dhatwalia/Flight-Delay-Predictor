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
        well: token('well'),
        line: token('line'),
        focus: token('focus'),
        ink: { DEFAULT: token('ink'), 2: token('ink-2'), 3: token('ink-3') },
        // Fills. Text on them is always night.
        sky: token('sky'),
        sage: token('sage'),
        lime: token('lime'),
        coral: token('coral'),
        orange: token('orange'),
        night: token('night'),
        up: token('coral'),
        down: token('sky'),
        risk: { low: token('lime'), medium: token('orange'), high: token('coral') },
      },
      fontFamily: {
        sans: ['"Host Grotesk"', 'system-ui', 'sans-serif'],
      },
      screens: { roomy: '1400px', short: { raw: '(max-height: 859px)' } },
      transitionTimingFunction: { out: 'cubic-bezier(0.22, 1, 0.36, 1)' },
      animation: {
        rise: 'rise 0.5s cubic-bezier(0.22, 1, 0.36, 1) backwards',
        grow: 'grow 0.7s cubic-bezier(0.22, 1, 0.36, 1)',
        tile: 'tile 1.2s ease-in-out infinite',
      },
      keyframes: {
        rise: { from: { transform: 'translateY(24px)', opacity: '0' }, to: { transform: 'none', opacity: '1' } },
        grow: { from: { transform: 'scaleX(0)' }, to: { transform: 'none' } },
        tile: { '0%, 100%': { opacity: '0.25' }, '50%': { opacity: '1' } },
      },
    },
  },
  plugins: [],
}
