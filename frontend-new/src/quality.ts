import './quality.css'

type Request = <T>(path: string, options?: RequestInit) => Promise<T>

type Counts = { correct: number; false_alarm: number; unanswered: number }
type Day = { date: string; confirmed: number; false_alarms: number; screen_warnings: number; unanswered: number }
type Summary = {
  by_type: Record<string, Counts>
  alert_precision: number | null
  real_answered: number
  false_alarm_filter: { caught_as_screen: number; still_red_false_alarms: number; caught_rate: number | null }
  unanswered_total: number
  daily: Day[]
  dataset: { positive: number; negative: number; missed_fire: number; total: number; next_target: number }
  guard_alerts_7d: number
}

const MIN_ANSWERS = 10

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text) node.textContent = text
  return node
}

function percent(value: number | null) {
  return value === null ? '-' : `${Math.round(value * 100)}%`
}

function card(label: string, value: string, detail: string, tone = '') {
  const node = el('article', `q-card ${tone}`.trim())
  node.append(el('span', 'q-label', label), el('strong', 'q-value', value), el('small', 'q-detail', detail))
  return node
}

function shortDate(iso: string) {
  const [, month, day] = iso.split('-')
  return `${day}/${month}`
}

function dailyChart(days: Day[]) {
  const wrap = el('div', 'q-chart')
  const peak = Math.max(1, ...days.map(day => day.confirmed + day.false_alarms + day.screen_warnings + day.unanswered))
  const parts: Array<[keyof Omit<Day, 'date'>, string, string]> = [
    ['confirmed', 'q-confirmed', 'Real fire alerts you confirmed'],
    ['false_alarms', 'q-false', 'False alarms (sounded red)'],
    ['screen_warnings', 'q-screen', 'Caught as a screen (yellow)'],
    ['unanswered', 'q-open', 'Not answered yet'],
  ]
  const bars = el('div', 'q-bars')
  days.forEach((day, index) => {
    const column = el('div', 'q-col')
    const total = day.confirmed + day.false_alarms + day.screen_warnings + day.unanswered
    const stack = el('div', 'q-stack')
    stack.title = `${shortDate(day.date)}: ${total} fire alerts`
    for (const [key, className] of parts) {
      if (!day[key]) continue
      const segment = el('i', className)
      segment.style.height = `${(day[key] / peak) * 100}%`
      segment.title = `${shortDate(day.date)}: ${day[key]} (${parts.find(p => p[0] === key)![2]})`
      stack.appendChild(segment)
    }
    column.append(stack, el('small', undefined, index % 2 === (days.length - 1) % 2 ? shortDate(day.date) : ''))
    bars.appendChild(column)
  })
  const legend = el('div', 'q-legend')
  for (const [, className, label] of parts) {
    const item = el('span')
    item.append(el('i', className), document.createTextNode(label))
    legend.appendChild(item)
  }
  wrap.append(bars, legend)
  return wrap
}

export async function mountQualityPanel(slot: HTMLElement, request: Request) {
  let summary: Summary
  try {
    summary = await request<Summary>('/feedback/summary?days=14')
  } catch {
    slot.remove()
    return
  }

  slot.textContent = ''
  slot.className = 'panel q-panel'
  const head = el('div', 'panel-heading')
  const title = el('div')
  title.append(el('p', 'eyebrow', 'DETECTION QUALITY'), el('h3', undefined, 'How well is fire detection doing?'))
  head.appendChild(title)

  const enough = summary.real_answered >= MIN_ANSWERS
  const filter = summary.false_alarm_filter
  const cards = el('div', 'q-cards')
  cards.append(
    card(
      'Alert accuracy',
      percent(summary.alert_precision),
      summary.real_answered
        ? `${summary.real_answered} red alerts answered${enough ? '' : ' - too few to trust yet'}`
        : 'Answer some red alerts to see this',
      summary.alert_precision !== null && summary.alert_precision < 0.5 ? 'warn' : '',
    ),
    card(
      'Phone/screen filter',
      percent(filter.caught_rate),
      filter.caught_as_screen + filter.still_red_false_alarms
        ? `${filter.caught_as_screen} caught as yellow, ${filter.still_red_false_alarms} still sounded red`
        : 'No non-fire alerts answered yet',
    ),
    card(
      'Waiting for your answer',
      String(summary.unanswered_total),
      summary.unanswered_total ? 'Press Correct or False alarm on them' : 'All fire alerts answered',
      summary.unanswered_total ? 'warn' : '',
    ),
    card(
      'Guard alerts (7 days)',
      String(summary.guard_alerts_7d),
      'People or movement while guard mode was on',
    ),
  )

  const chartBox = el('div', 'q-box')
  chartBox.append(el('p', 'q-label', 'Fire alerts per day (last 14 days)'), dailyChart(summary.daily))

  const data = summary.dataset
  const progress = Math.min(100, Math.round((data.total / data.next_target) * 100))
  const trainBox = el('div', 'q-box')
  const meter = el('div', 'q-meter')
  const fill = el('i')
  fill.style.width = `${progress}%`
  meter.appendChild(fill)
  trainBox.append(
    el('p', 'q-label', 'Training data collected'),
    el('strong', 'q-value', `${data.total} / ${data.next_target}`),
    meter,
    el('small', 'q-detail',
      `${data.positive} real-fire examples, ${data.negative} not-fire examples, ${data.missed_fire} missed fires you reported. ` +
      (data.positive === 0 ? 'No real-fire examples yet: use Missed fire or answer real alerts.' : 'Keep a mix of real fire and look-alikes.')),
  )

  const grid = el('div', 'q-grid')
  grid.append(chartBox, trainBox)
  slot.append(head, cards, grid)
}
