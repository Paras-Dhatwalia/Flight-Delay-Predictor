// Colours follow the API's risk level, so the dial, label and map route always agree
const RISK_STYLES = {
  Low:    { text: 'text-risk-low',    bg: 'bg-risk-low' },
  Medium: { text: 'text-risk-medium', bg: 'bg-risk-medium' },
  High:   { text: 'text-risk-high',   bg: 'bg-risk-high' },
}

export const riskStyle = (level) => RISK_STYLES[level] || RISK_STYLES.Medium
