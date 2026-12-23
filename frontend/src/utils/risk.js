// Colours follow the API's risk level, so the dial, label and map route always agree.
// `token` is the colour's name in index.css, `step` its place among the three levels.
const RISK_STYLES = {
  Low:    { bg: 'bg-risk-low',    token: 'lime',   step: 1 },
  Medium: { bg: 'bg-risk-medium', token: 'orange', step: 2 },
  High:   { bg: 'bg-risk-high',   token: 'coral',  step: 3 },
}

export const riskStyle = (level) => RISK_STYLES[level] || RISK_STYLES.Medium
