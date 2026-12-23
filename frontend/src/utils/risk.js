// Colours follow the API's risk level, so the dial, label and map route always agree.
// Each level also has its own shape: circle, diamond, triangle.
const RISK_STYLES = {
  Low:    { bg: 'bg-risk-low',    fill: 'fill-risk-low',    stroke: 'stroke-risk-low', token: 'lime',   shape: 'circle' },
  Medium: { bg: 'bg-risk-medium', fill: 'fill-risk-medium', stroke: 'stroke-risk-medium', token: 'orange', shape: 'diamond' },
  High:   { bg: 'bg-risk-high',   fill: 'fill-risk-high',   stroke: 'stroke-risk-high', token: 'coral',  shape: 'triangle' },
}

export const riskStyle = (level) => RISK_STYLES[level] || RISK_STYLES.Medium
