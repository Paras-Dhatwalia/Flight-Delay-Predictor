// When the page is hosted inside Streamlit there is no API to call. Requests go to the
// Python script around the page as messages, and its replies come back the same way.
const TIMEOUT = 90000 // the first one may wait for the model to load

const waiting = new Map() // id: { path, body, settle }
let ready = false

const send = (type, data) => window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, '*')

// All unanswered requests go every time: Streamlit only keeps the newest message
const sendWaiting = () =>
  send('streamlit:setComponentValue', {
    dataType: 'json',
    value: [...waiting].map(([id, { path, body }]) => ({ id, path, body })),
  })

const fail = (message, more) => Object.assign(new Error(message), more)

export function startBridge() {
  window.addEventListener('message', ({ source, data }) => {
    if (source !== window.parent || data?.type !== 'streamlit:render') return
    const replies = data.args?.replies ?? {}
    for (const [id, reply] of Object.entries(replies)) waiting.get(id)?.settle(reply)
    if (!ready && waiting.size) sendWaiting() // asked before Streamlit was listening
    ready = true
  })
  send('streamlit:componentReady', { apiVersion: 1 })
}

export const post = (path, body, { signal } = {}) =>
  new Promise((resolve, reject) => {
    const id = Math.random().toString(36).slice(2)
    const finish = (settle, value) => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
      waiting.delete(id)
      settle(value)
    }
    const abort = () => finish(reject, fail('canceled', { code: 'ERR_CANCELED' }))
    const timer = setTimeout(() => finish(reject, fail('timeout', { code: 'ECONNABORTED' })), TIMEOUT)
    if (signal?.aborted) return abort()
    signal?.addEventListener('abort', abort)
    waiting.set(id, {
      path,
      body,
      settle: ({ status, data }) =>
        status === 200 ? finish(resolve, { data }) : finish(reject, fail(`HTTP ${status}`, { response: { status, data } })),
    })
    if (ready) sendWaiting()
  })
