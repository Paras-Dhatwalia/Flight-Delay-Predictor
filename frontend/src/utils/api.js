import axios from 'axios'
import { post, startBridge } from './streamlitBridge'

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const inStreamlit = import.meta.env.MODE === 'streamlit'
if (inStreamlit) startBridge()

const api = inStreamlit ? { post } : axios.create({
  baseURL: API_BASE,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
})

const toRequest = (formData) => ({
  airline:              formData.airline.toUpperCase().trim(),
  origin:               formData.origin.toUpperCase().trim(),
  destination:          formData.destination.toUpperCase().trim(),
  scheduled_departure:  formData.scheduled_departure,
  tail_number:          formData.tail_number?.toUpperCase().trim() || null,
})

export const predictDelay = async (formData, signal) => {
  const response = await api.post('/predict', toRequest(formData), { signal })
  return response.data
}

// The same flight at other hours of its day
export const departureTimes = async (formData, signal) => {
  const response = await api.post('/departure-times', toRequest(formData), { signal })
  return response.data
}

// What went wrong, in words, and which field to correct if one is to blame
export function explainError(err) {
  const { detail, error, field } = err.response?.data ?? {}
  if (detail || error) return { message: detail || error, field }
  if (err.code === 'ECONNABORTED') return { message: 'The prediction service took too long to answer.' }
  if (!err.response && err.isAxiosError) return { message: "Can't reach the prediction service. Check that it is running." }
  return { message: err.message || 'Prediction failed. Please try again.' }
}

export const checkHealth = async () => {
  const response = await api.get('/health')
  return response.data
}
