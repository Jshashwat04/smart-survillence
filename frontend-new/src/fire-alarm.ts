import './fire-alarm.css'
import { notifyAlarm } from './notifications'

type FeedbackLabel = 'correct' | 'false_alarm'
type AlarmAlert = { id: number; title?: string; event_type?: string; camera_name?: string; status?: string; feedback?: FeedbackLabel | null }
type Fetcher = () => Promise<{ items: AlarmAlert[] }>
type FeedbackSubmitter = (alertId: number, label: FeedbackLabel, note: string) => Promise<unknown>

const POLL_MS = 1500
let timer: number | null = null
let seenIds: Set<number> | null = null
let audio: AudioContext | null = null
let sirenTimer: number | null = null
let screenBellTimer: number | null = null
let screenBellsRemaining = 0
let banner: HTMLElement | null = null
let guardBannerShowing = false
let onGuardAcknowledged: (() => void) | null = null

function isScreenFire(a: AlarmAlert) {
  return (a.event_type || '').toUpperCase() === 'SCREEN_FIRE_SUSPECTED'
}

function isGuardAlert(a: AlarmAlert) {
  return (a.event_type || '').toUpperCase().startsWith('GUARD_')
}

function isTamper(a: AlarmAlert) {
  return (a.event_type || '').toUpperCase() === 'CAMERA_TAMPER'
}

function isFireOrSmoke(a: AlarmAlert) {
  if (isGuardAlert(a) || isTamper(a)) return true
  const text = `${a.event_type || ''} ${a.title || ''}`.toUpperCase()
  return text.includes('FIRE') || text.includes('SMOKE')
}

function acceptsFeedback(a: AlarmAlert) {
  return ['FIRE', 'SMOKE', 'SCREEN_FIRE_SUSPECTED'].includes((a.event_type || '').toUpperCase())
}

function ensureAudio() {
  if (!audio) audio = new AudioContext()
  if (audio.state === 'suspended') void audio.resume()
  return audio
}

// Browsers only allow sound after the user has clicked the page once.
window.addEventListener('pointerdown', () => { try { ensureAudio() } catch { /* ignore */ } }, { once: true })

function beep(freq: number, start: number, length: number) {
  const ctx = ensureAudio()
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.type = 'square'
  osc.frequency.value = freq
  gain.gain.setValueAtTime(0.0001, start)
  gain.gain.exponentialRampToValueAtTime(0.4, start + 0.02)
  gain.gain.exponentialRampToValueAtTime(0.0001, start + length)
  osc.connect(gain).connect(ctx.destination)
  osc.start(start)
  osc.stop(start + length + 0.05)
}

function sirenCycle() {
  const ctx = ensureAudio()
  const t = ctx.currentTime
  beep(960, t, 0.4)
  beep(720, t + 0.45, 0.4)
}

function bell(start: number) {
  const ctx = ensureAudio()
  for (const [frequency, volume] of [[880, 0.22], [1320, 0.1]]) {
    const oscillator = ctx.createOscillator()
    const gain = ctx.createGain()
    oscillator.type = 'sine'
    oscillator.frequency.value = frequency
    gain.gain.setValueAtTime(0.0001, start)
    gain.gain.exponentialRampToValueAtTime(volume, start + 0.015)
    gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.32)
    oscillator.connect(gain).connect(ctx.destination)
    oscillator.start(start)
    oscillator.stop(start + 0.36)
  }
}

function stopScreenBells() {
  if (screenBellTimer !== null) window.clearInterval(screenBellTimer)
  screenBellTimer = null
  screenBellsRemaining = 0
}

function startSiren() {
  if (sirenTimer !== null) return
  stopScreenBells()
  sirenCycle()
  sirenTimer = window.setInterval(sirenCycle, 900)
}

function stopSiren() {
  if (sirenTimer !== null) window.clearInterval(sirenTimer)
  sirenTimer = null
}

function ringScreenWarningBells() {
  stopSiren()
  stopScreenBells()
  screenBellsRemaining = 5
  const strike = () => {
    const ctx = ensureAudio()
    bell(ctx.currentTime)
    screenBellsRemaining -= 1
    if (screenBellsRemaining === 0) stopScreenBells()
  }
  strike()
  if (screenBellsRemaining > 0) screenBellTimer = window.setInterval(strike, 550)
}

function showBanner(alert: AlarmAlert, submitFeedback?: FeedbackSubmitter) {
  const screenFire = isScreenFire(alert)
  const tamper = isTamper(alert)
  const guard = isGuardAlert(alert) || tamper  // both re-arm on Acknowledge
  guardBannerShowing = guard
  const isFire = `${alert.event_type || ''} ${alert.title || ''}`.toUpperCase().includes('FIRE')
  if (!banner) {
    banner = document.createElement('div')
    banner.setAttribute('role', 'alert')
    document.body.appendChild(banner)
  }
  banner.className = `fire-alarm-banner${screenFire ? ' screen-fire-warning' : ''}`
  banner.innerHTML = ''
  const text = document.createElement('span')
  if (tamper) {
    text.textContent = `CAMERA TAMPERING: ${alert.camera_name || 'Unknown camera'} may be covered, blurred or moved. Check it now.`
  } else if (guard) {
    const camera = alert.camera_name || 'Unknown camera'
    text.textContent = (alert.event_type || '').toUpperCase() === 'GUARD_PERSON'
      ? `GUARD MODE: person detected - ${camera}. Nobody should be here.`
      : `GUARD MODE: movement detected - ${camera}. Check the area.`
  } else if (screenFire) {
    text.textContent = 'Fire detected probably on some screen, please check it manually.'
  } else {
    const label = isFire ? 'FIRE DETECTED' : 'SMOKE DETECTED'
    const camera = alert.camera_name || 'Unknown camera'
    text.textContent = `${label} - ${camera}. Check the camera and the area now.`
  }
  const feedback = document.createElement('div')
  feedback.className = 'fire-alarm-feedback'
  if (alert.feedback) {
    feedback.textContent = `Feedback saved: ${alert.feedback === 'correct' ? 'Correct' : 'False alarm'}`
  } else if (submitFeedback && alert.id > 0 && acceptsFeedback(alert)) {
    const question = document.createElement('span')
    question.textContent = screenFire ? 'Was this warning correct?' : `Was this a real ${isFire ? 'fire' : 'smoke'}?`
    feedback.appendChild(question)
    const noteInput = document.createElement('input')
    noteInput.type = 'text'
    noteInput.maxLength = 500
    noteInput.placeholder = 'Note (optional): e.g. phone, tilted'
    noteInput.className = 'fire-alarm-note'
    feedback.appendChild(noteInput)
    for (const [label, caption] of [['correct', 'Correct'], ['false_alarm', 'False alarm']] as const) {
      const feedbackButton = document.createElement('button')
      feedbackButton.textContent = caption
      feedbackButton.onclick = async () => {
        feedbackButton.disabled = true
        try {
          await submitFeedback(alert.id, label, noteInput.value.trim())
          question.textContent = 'Feedback saved. Thank you.'
          feedback.querySelectorAll('button, input').forEach(element => element.remove())
          acknowledge(true) // answering the alarm also silences it and closes the banner
        } catch (error) {
          question.textContent = error instanceof Error
            ? `Could not save feedback: ${error.message}`
            : 'Could not save feedback.'
          feedbackButton.disabled = false
        }
      }
      feedback.appendChild(feedbackButton)
    }
  }
  const button = document.createElement('button')
  button.textContent = 'Acknowledge'
  button.onclick = () => acknowledge(true)
  banner.append(text)
  if (feedback.childNodes.length) banner.append(feedback)
  banner.append(button)
  banner.hidden = false
  if (screenFire) ringScreenWarningBells()
  else startSiren()
  notifyAlarm('SentinelAI alarm', text.textContent || 'Alarm')
}

function acknowledge(userPressed = false) {
  // Acknowledging a guard alarm re-arms it: movement right after alarms again straight away.
  if (userPressed && guardBannerShowing && onGuardAcknowledged) onGuardAcknowledged()
  guardBannerShowing = false
  stopSiren()
  stopScreenBells()
  if (banner) banner.hidden = true
}

async function poll(fetchAlerts: Fetcher, submitFeedback: FeedbackSubmitter) {
  try {
    const { items } = await fetchAlerts()
    if (seenIds === null) {
      // First load: remember what already exists so old alerts do not sound the siren.
      seenIds = new Set(items.map(a => a.id))
      return
    }
    const fresh = items.filter(a => !seenIds!.has(a.id) && isFireOrSmoke(a))
    items.forEach(a => seenIds!.add(a.id))
    if (fresh.length) {
      const confirmedFire = fresh.find(
        a => !isGuardAlert(a) && !isTamper(a) && !isScreenFire(a) && `${a.event_type} ${a.title}`.toUpperCase().includes('FIRE'),
      )
      showBanner(confirmedFire || fresh.find(isTamper) || fresh.find(isGuardAlert) || fresh.find(isScreenFire) || fresh[0], submitFeedback)
    }
  } catch { /* the next poll will retry */ }
}

export function startFireAlarm(fetchAlerts: Fetcher, submitFeedback: FeedbackSubmitter, guardAcknowledged?: () => void) {
  if (timer !== null) return
  onGuardAcknowledged = guardAcknowledged || null
  void poll(fetchAlerts, submitFeedback)
  timer = window.setInterval(() => { void poll(fetchAlerts, submitFeedback) }, POLL_MS)
}

export function stopFireAlarm() {
  if (timer !== null) window.clearInterval(timer)
  timer = null
  seenIds = null
  acknowledge()
}

/** Plays the alarm and banner once so the user can check their speakers. */
export function testFireAlarm() {
  showBanner({ id: -1, event_type: 'FIRE', camera_name: 'Test (no real fire)' })
}
