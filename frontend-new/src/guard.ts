import './guard.css'

type Request = <T>(path: string, options?: RequestInit) => Promise<T>

type GuardConfig = {
  enabled: boolean
  schedule_enabled: boolean
  days: number[]
  start: string
  end: string
  detect_people: boolean
  detect_motion: boolean
}
type GuardStatus = { active: boolean; reason: 'manual' | 'schedule' | 'off'; config: GuardConfig }

const DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
const REASON_TEXT: Record<string, string> = {
  manual: 'Switched on by you',
  schedule: 'Switched on by the schedule',
  off: 'Not watching right now',
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text) node.textContent = text
  return node
}

function toggle(label: string, hint: string, checked: boolean, onChange: (value: boolean) => void) {
  const row = el('label', 'guard-toggle')
  const text = el('span', 'guard-toggle-text')
  text.append(el('strong', undefined, label), el('small', undefined, hint))
  const input = el('input')
  input.type = 'checkbox'
  input.checked = checked
  input.onchange = () => onChange(input.checked)
  const track = el('span', 'guard-switch')
  row.append(text, input, track)
  return { row, input }
}

const FULL_DAY_NAMES = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

function daysPhrase(days: number[]): string {
  const sorted = [...days].sort()
  if (sorted.length === 7) return 'every day'
  if (sorted.join() === '0,1,2,3,4') return 'every weekday (Monday to Friday)'
  if (sorted.join() === '5,6') return 'every Saturday and Sunday'
  const names = sorted.map(day => FULL_DAY_NAMES[day])
  if (names.length === 1) return `every ${names[0]}`
  return `every ${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`
}

function timePhrase(start: string, end: string): string {
  if (start === end) return 'all day (24 hours)'
  if (start < end) return `from ${start} to ${end}`
  return `from ${start} to ${end} the next morning`
}

/** One plain sentence describing the schedule exactly as it is set. */
export function describeScheduleSentence(config: GuardConfig): string {
  if (!config.days.length) return 'No days are selected, so the schedule will never switch guard mode on.'
  const sentence = `Guard mode will be ON ${timePhrase(config.start, config.end)}, ${daysPhrase(config.days)}.`
  return config.schedule_enabled ? sentence : `${sentence} (The schedule is switched off right now.)`
}

export function describeSchedule(config: GuardConfig): string {
  if (!config.days.length) return 'no days selected'
  return `${daysPhrase(config.days)}, ${config.start} to ${config.end}`
}

/** Small status card for the Overview page. */
export async function mountGuardChip(slot: HTMLElement, request: Request, openGuardPage: () => void) {
  try {
    const status = await request<GuardStatus>('/guard')
    slot.className = `guard-chip ${status.active ? 'on' : 'off'}`
    slot.textContent = ''
    const dot = el('i')
    const text = el('span', undefined, status.active
      ? `Guard mode is ON - ${REASON_TEXT[status.reason].toLowerCase()}`
      : status.config.schedule_enabled
        ? `Guard mode is off - schedule: ${describeSchedule(status.config)}`
        : 'Guard mode is off')
    const open = el('button', undefined, 'Guard settings')
    open.onclick = openGuardPage
    slot.append(dot, text, open)
  } catch {
    slot.remove()
  }
}

/** The full Guard mode page: manual toggle, weekly schedule and what to watch for. */
export async function mountGuardPage(root: HTMLElement, request: Request, notify: (message: string, isError?: boolean) => void) {
  root.textContent = ''
  let status: GuardStatus
  try {
    status = await request<GuardStatus>('/guard')
  } catch (error) {
    root.append(el('p', 'guard-error', error instanceof Error ? error.message : 'Could not load guard settings'))
    return
  }
  const config: GuardConfig = { ...status.config, days: [...status.config.days] }

  const page = el('div', 'guard-page')
  const banner = el('section', 'guard-banner')
  const bannerTitle = el('strong')
  const bannerText = el('span')
  banner.append(bannerTitle, bannerText)

  function paintBanner(current: GuardStatus) {
    banner.className = `guard-banner ${current.active ? 'on' : 'off'}`
    bannerTitle.textContent = current.active ? 'GUARD MODE IS ON' : 'Guard mode is off'
    bannerText.textContent = current.active
      ? `${REASON_TEXT[current.reason]}. Any person or larger movement raises the alarm.`
      : 'Nothing will alarm for people or movement. Fire and smoke detection is always on.'
  }
  paintBanner(status)

  const saved = el('small', 'guard-saved')
  let saveTimer: number | null = null
  let saving = false

  async function save() {
    saving = true
    saved.textContent = 'Saving...'
    try {
      const result = await request<GuardStatus>('/guard', { method: 'PUT', body: JSON.stringify(config) })
      paintBanner(result)
      saved.textContent = 'Saved'
    } catch (error) {
      saved.textContent = ''
      notify(error instanceof Error ? error.message : 'Could not save guard settings', true)
    } finally {
      saving = false
    }
  }
  function queueSave() {
    if (saveTimer !== null) window.clearTimeout(saveTimer)
    saved.textContent = 'Saving...'
    saveTimer = window.setTimeout(() => { void save() }, 400)
  }

  const manual = toggle('Guard mode now', 'Switch on to watch for people and movement immediately, until you switch it off.', config.enabled, value => {
    config.enabled = value
    queueSave()
  })

  const scheduleCard = el('section', 'panel guard-card')
  const summary = el('p', 'guard-summary')
  const paintSummary = () => { summary.textContent = describeScheduleSentence(config) }

  const scheduleToggle = toggle('Use a weekly schedule', 'Guard mode switches itself on during these hours, even if the switch above is off.', config.schedule_enabled, value => {
    config.schedule_enabled = value
    scheduleBody.classList.toggle('disabled', !value)
    paintSummary()
    queueSave()
  })

  const scheduleBody = el('div', 'guard-schedule')
  scheduleBody.classList.toggle('disabled', !config.schedule_enabled)

  const dayRow = el('div', 'guard-days')
  DAY_NAMES.forEach((name, index) => {
    const chip = el('button', `guard-day${config.days.includes(index) ? ' active' : ''}`, name)
    chip.type = 'button'
    chip.onclick = () => {
      const on = !config.days.includes(index)
      config.days = on ? [...config.days, index].sort() : config.days.filter(day => day !== index)
      chip.classList.toggle('active', on)
      paintSummary()
      queueSave()
    }
    dayRow.appendChild(chip)
  })

  const timeRow = el('div', 'guard-times')
  const makeTime = (label: string, value: string, assign: (v: string) => void) => {
    const wrap = el('label', undefined, label)
    const input = el('input')
    input.type = 'time'
    input.value = value
    input.onchange = () => { if (input.value) { assign(input.value); paintSummary(); queueSave() } }
    wrap.appendChild(input)
    return wrap
  }
  timeRow.append(
    makeTime('From', config.start, value => { config.start = value }),
    makeTime('Until', config.end, value => { config.end = value }),
  )
  const scheduleHint = el('small', 'guard-hint',
    'Example: 20:00 until 07:00 guards the night. A night belongs to the day it starts on, so Friday 20:00 to Saturday 07:00 is a Friday night. Times use this computer\'s clock.')
  paintSummary()
  scheduleBody.append(el('p', 'guard-label', 'Days'), dayRow, timeRow, summary, scheduleHint)
  scheduleCard.append(scheduleToggle.row, scheduleBody)

  const watchCard = el('section', 'panel guard-card')
  const people = toggle('People', 'Alarm when anyone is seen for a couple of seconds.', config.detect_people, value => {
    config.detect_people = value
    queueSave()
  })
  const motion = toggle('Moving objects', 'Alarm when something larger moves: a chair, bottle, mouse, keyboard, a door. Tiny movement (insects, a rat) is ignored.', config.detect_motion, value => {
    config.detect_motion = value
    queueSave()
  })
  watchCard.append(el('p', 'guard-label', 'What to watch for'), people.row, motion.row)

  const manualCard = el('section', 'panel guard-card')
  manualCard.append(manual.row)

  const note = el('p', 'guard-hint',
    'When guard mode is on, the alarm works like the fire alarm: a loud siren and a red banner until you press Acknowledge. Fire and smoke detection stays on at all times.')

  page.append(banner, manualCard, scheduleCard, watchCard, saved, note)
  root.appendChild(page)

  // Keep the banner right when the schedule starts or ends while this page is open.
  const refresh = window.setInterval(async () => {
    if (!root.isConnected) { window.clearInterval(refresh); return }
    if (saving || saveTimer !== null) return
    try { paintBanner(await request<GuardStatus>('/guard')) } catch { /* try again next time */ }
  }, 30000)
}
