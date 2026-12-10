import './style.css'
import './camera-preview.css'
import './camera-form.css'
import './zone-editor.css'
import { startFireAlarm, stopFireAlarm, testFireAlarm } from './fire-alarm'
import { openMissedFire } from './missed-fire'
import { enableNotifications, notificationsEnabled, notificationsSupported } from './notifications'
import { mountGuardChip, mountGuardPage } from './guard'
import { mountQualityPanel } from './quality'
import { loadingSkeleton, setBusy } from './loading'

type User = { username: string; full_name?: string; role: string }
type Camera = { id: number; name: string; camera_id: string; source: string; location?: string; status: string; enabled: boolean }
type Zone = { id: number; camera_id: number; name: string; zone_type: string; coordinates: { x: number; y: number }[]; enabled: boolean; rules: string[]; color: string }
type PipelineStatus = { is_running: boolean; frame_count: number; detection_count: number; current_person_count: number; current_object_counts?: Record<string, number>; fps: number; capture_fps: number; inference_fps: number; inference_ms: number; error_message?: string | null }
type Summary = { total_cameras: number; active_cameras: number; events_today: number; active_alerts: number; current_people_detected: number; model_loaded: boolean; avg_inference_ms: number }
type FeedbackLabel = 'correct' | 'false_alarm'
type Alert = { id: number; title: string; description?: string; severity: string; status: string; camera_name?: string; event_type?: string; created_at?: string; feedback?: FeedbackLabel | null }
type Event = { id: number; event_type: string; severity: string; description?: string; camera_name?: string; timestamp?: string; status?: string }

const app = document.querySelector<HTMLDivElement>('#app')!
const apiRoot = '/api'
let token = localStorage.getItem('sentinel_token')
let user: User | null = JSON.parse(localStorage.getItem('sentinel_user') || 'null')
let activeView = 'overview'
let summary: Summary | null = null
let cameras: Camera[] = []
let alerts: Alert[] = []
let events: Event[] = []
let zoneCameraId: number | null = null
let cameraZones: Zone[] = []
let zoneDragStart: { x: number; y: number } | null = null
let zoneDraft: { x: number; y: number }[] | null = null
let pipelineStatuses: Record<string, PipelineStatus> = {}
let statusPollTimer: number | null = null
let dataLoaded = false
const connectingCameras = new Map<number, number>() // camera id -> give-up time (ms)

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  headers.set('Content-Type', 'application/json')
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const response = await fetch(`${apiRoot}${path}`, { ...options, headers })
  if (response.status === 401) { logout(); throw new Error('Session expired') }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail || 'Request failed')
  }
  return response.status === 204 ? undefined as T : response.json()
}

function formatDate(value?: string) { return value ? new Date(value).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '—' }
function escapeHtml(value: unknown) { return String(value ?? '').replace(/[&<>'"]/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[char] || char)) }
function severityClass(value?: string) { return `severity-${String(value || 'low').toLowerCase()}` }
function setMessage(message: string, error = false) { const node = document.querySelector('#toast'); if (node) { node.textContent = message; node.className = `toast ${error ? 'error' : 'show'}`; setTimeout(() => node.className = 'toast', 3500) } }

function loginView() {
  app.innerHTML = `<main class="login-shell"><div class="login-panel"><div class="brand-mark">S<span>/</span>A</div><p class="eyebrow">SENTINELAI CONTROL</p><h1>Know what is<br><em>happening now.</em></h1><p class="login-copy">A focused command center for live camera intelligence, evidence, and response.</p><form id="login-form"><label>Operator ID<input name="username" value="admin" autocomplete="username" required></label><label>Passphrase<input name="password" value="admin123" type="password" autocomplete="current-password" required></label><button class="primary-button" type="submit">Enter control room <span>↗</span></button><p class="login-hint">Default operator: admin / admin123</p></form><div class="login-foot"><span class="pulse-dot"></span> AI monitoring system ready</div></div><div class="login-art"><div class="radar"><i></i><i></i><i></i><strong>LIVE<br>WATCH</strong></div><div class="art-label"><span>24 / 7</span><small>situational awareness</small></div></div></main><div id="toast" class="toast"></div>`
  document.querySelector<HTMLFormElement>('#login-form')!.onsubmit = async (event) => {
    event.preventDefault(); const form = new FormData(event.currentTarget as HTMLFormElement)
    const button = document.querySelector<HTMLButtonElement>('#login-form button')!; button.disabled = true; button.textContent = 'Connecting...'
    try { const result = await request<{ access_token: string; username: string; full_name?: string; role: string }>('/auth/login', { method: 'POST', body: JSON.stringify({ username: form.get('username'), password: form.get('password') }) }); token = result.access_token; user = result; localStorage.setItem('sentinel_token', token); localStorage.setItem('sentinel_user', JSON.stringify(user)); renderShell(); await loadData() } catch (error) { setMessage(error instanceof Error ? error.message : 'Login failed', true); button.disabled = false; button.innerHTML = 'Enter control room <span>↗</span>' }
  }
}

function renderShell() {
  app.innerHTML = `<div class="app-shell"><aside class="sidebar"><div class="brand"><div class="brand-mark">S<span>/</span>A</div><div><strong>SENTINEL<span>AI</span></strong><small>CONTROL ROOM</small></div></div><div class="side-label">Workspace</div><nav>${[['overview','⌂','Overview'],['cameras','◉','Cameras'],['alerts','!','Alerts'],['events','≋','Event log'],['analytics','◌','Analytics'],['guard','◍','Guard mode']].map(([id, icon, label]) => `<button class="nav-item ${activeView === id ? 'active' : ''}" data-view="${id}"><b>${icon}</b>${label}<span class="nav-count" data-count="${id}"></span></button>`).join('')}</nav><div class="sidebar-bottom"><div class="system-mini"><span class="pulse-dot"></span><div><strong>System nominal</strong><small>All services responding</small></div></div><button class="user-menu" id="logout"><span class="avatar">${escapeHtml((user?.full_name || user?.username || 'A').slice(0, 1).toUpperCase())}</span><span><strong>${escapeHtml(user?.full_name || user?.username || 'Operator')}</strong><small>${escapeHtml(user?.role || 'operator')}</small></span><b>↪</b></button></div></aside><main class="main-content"><header class="topbar"><div><p class="eyebrow">MONDAY · ${new Date().toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' }).toUpperCase()}</p><h2 id="page-title">${pageTitle()}</h2></div><div class="top-actions"><span class="live-indicator"><i></i> LIVE</span><button class="icon-button" id="refresh" title="Refresh data">↻</button><div class="top-avatar">${escapeHtml((user?.full_name || user?.username || 'A').slice(0, 1).toUpperCase())}</div></div></header><section id="view"></section></main></div><div id="toast" class="toast"></div>`
  document.querySelectorAll<HTMLButtonElement>('[data-view]').forEach(button => button.onclick = () => { activeView = button.dataset.view || 'overview'; renderShell(); renderCurrentView() })
  document.querySelector<HTMLButtonElement>('#logout')!.onclick = logout
  document.querySelector<HTMLButtonElement>('#refresh')!.onclick = async event => { const done = setBusy(event.currentTarget as HTMLButtonElement); try { await loadData(true) } finally { done() } }
  renderCurrentView()
  startStatusPolling()
  const refreshButton = document.querySelector<HTMLButtonElement>('#refresh')
  if (refreshButton && !document.querySelector('#test-alarm')) {
    const testButton = document.createElement('button')
    testButton.id = 'test-alarm'
    testButton.className = 'test-alarm-button'
    testButton.textContent = 'Test alarm'
    testButton.onclick = () => testFireAlarm()
    refreshButton.after(testButton)
    const missedButton = document.createElement('button')
    missedButton.id = 'missed-fire'
    missedButton.className = 'missed-fire-button'
    missedButton.textContent = 'Missed fire'
    missedButton.title = 'Report a fire or smoke the system did not alert on, so it can learn from it'
    missedButton.onclick = () => openMissedFire({
      cameras: cameras.filter(camera => pipelineStatuses[String(camera.id)]?.is_running).map(camera => ({ id: camera.id, name: camera.name })),
      request,
      notify: setMessage,
    })
    testButton.after(missedButton)
    if (notificationsSupported()) {
      const notifyButton = document.createElement('button')
      notifyButton.id = 'notify-toggle'
      notifyButton.className = 'missed-fire-button'
      const label = () => { notifyButton.textContent = notificationsEnabled() ? 'Notifications on' : 'Enable notifications' }
      label()
      notifyButton.title = 'Show a desktop/phone notification for alarms when this tab is in the background'
      notifyButton.onclick = async () => {
        const done = setBusy(notifyButton)
        const ok = await enableNotifications().finally(done)
        label()
        if (!ok) setMessage('Notifications are blocked. Allow them in the browser site settings.')
      }
      missedButton.after(notifyButton)
    }
  }
  startFireAlarm(
    () => request<{ items: Alert[] }>('/alerts?page_size=20'),
    (alertId, label, note) => request(`/alerts/${alertId}/feedback`, {
      method: 'PATCH',
      body: JSON.stringify({ label, note: note || null }),
    }),
    () => { void request('/guard/acknowledge', { method: 'POST' }).catch(() => undefined) },
  )
}

function mountExtras(view: HTMLElement) {
  if (activeView === 'guard') {
    const root = view.querySelector<HTMLElement>('#guard-root')
    if (root) void mountGuardPage(root, request, setMessage)
    return
  }
  if (activeView !== 'overview' && activeView !== 'analytics') return
  const panel = document.createElement('section')
  panel.className = 'panel q-panel'
  view.appendChild(panel)
  void mountQualityPanel(panel, request)
  if (activeView === 'overview') {
    const chip = document.createElement('div')
    view.prepend(chip)
    void mountGuardChip(chip, request, () => { activeView = 'guard'; renderShell() })
  }
}

function pageTitle() { return ({ overview: 'Operations overview', cameras: 'Camera network', alerts: 'Alert queue', events: 'Event log', analytics: 'Analytics', guard: 'Guard mode' } as Record<string, string>)[activeView] }
function visibleCameras() { return cameras.filter(camera => camera.enabled) }
function visibleActiveCameraCount() { return visibleCameras().filter(camera => pipelineStatuses[String(camera.id)]?.is_running).length }
function cameraLayoutClass() { return visibleCameras().length === 1 ? 'single-camera' : '' }
function renderCurrentView() { const view = document.querySelector('#view'); if (!view) return; if (!dataLoaded && activeView !== 'guard') { view.innerHTML = loadingSkeleton(); return }; if (activeView === 'overview') view.innerHTML = overviewView(); if (activeView === 'cameras') view.innerHTML = camerasView(); if (activeView === 'alerts') view.innerHTML = alertsView(); if (activeView === 'events') view.innerHTML = eventsView(); if (activeView === 'analytics') view.innerHTML = analyticsView(); if (activeView === 'guard') view.innerHTML = '<div id="guard-root"></div>'; bindViewActions(); bindZoneButtons(); bindAlertFeedbackActions(); mountExtras(view as HTMLElement) }

function overviewView() { return `<div class="view-intro"><div><p class="eyebrow accent">SITUATION REPORT</p><p class="lead">Your network is watching. Here is the signal worth your attention.</p></div><span class="updated">Updated just now</span></div><div class="metric-grid">${metric('Cameras online', `${visibleActiveCameraCount()} / ${visibleCameras().length}`, '↗', 'healthy')}${metric('Active alerts', String(summary?.active_alerts || 0), '!', summary?.active_alerts ? 'warning' : 'healthy')}${metric('Events today', String(summary?.events_today || 0), '≋', 'neutral')}${metric('People detected', String(summary?.current_people_detected || 0), '◉', 'neutral')}</div><div class="content-grid"><section class="panel camera-panel"><div class="panel-heading"><div><p class="eyebrow">LIVE NETWORK</p><h3>Camera feeds</h3></div><button class="text-button" data-view-link="cameras">View all ↗</button></div><div class="camera-list ${cameraLayoutClass()}">${visibleCameras().slice(0, 4).map(cameraCard).join('') || emptyState('No cameras configured yet.')}</div></section><section class="panel alert-panel"><div class="panel-heading"><div><p class="eyebrow">RESPONSE QUEUE</p><h3>Latest alerts</h3></div><button class="text-button" data-view-link="alerts">Open queue ↗</button></div>${alerts.slice(0, 4).map(alertRow).join('') || emptyState('No alerts in the queue.')}</section></div>` }
function metric(label: string, value: string, icon: string, tone: string) { return `<article class="metric-card"><div class="metric-top"><span>${label}</span><b class="metric-icon ${tone}">${icon}</b></div><strong ${label === 'People detected' ? 'data-person-total' : ''}>${value}</strong><small>${label === 'Cameras online' ? 'network availability' : label === 'Active alerts' ? 'requiring review' : 'across all cameras'}</small></article>` }
function cameraCard(camera: Camera) { const pipeline = pipelineStatuses[String(camera.id)]; const online = Boolean(pipeline?.is_running); const people = online ? pipeline?.current_person_count ?? 0 : '—'; const connecting = !online && (connectingCameras.get(camera.id) ?? 0) > Date.now(); return `<article class="camera-card"><div class="camera-preview ${online ? 'online' : ''} ${connecting ? 'connecting' : ''}">${online ? `<img src="${apiRoot}/surveillance/stream/${camera.id}" alt="${escapeHtml(camera.name)} live feed" onload="this.parentElement.classList.add('feed-ready')" onerror="this.style.display='none';this.parentElement.classList.add('feed-ready')">` : `<div class="offline-art"><span>OFFLINE</span><small>Stream inactive</small></div>`}<span class="camera-status ${online ? 'on' : ''}"><i></i>${online ? 'LIVE' : 'OFFLINE'}</span><span class="camera-id">${escapeHtml(camera.camera_id)}</span></div><div class="camera-meta"><div><strong>${escapeHtml(camera.name)}</strong><small>${escapeHtml(camera.location || 'Location not set')}</small><small class="person-count" data-person-count="${camera.id}">People now: ${people}</small><small class="person-count" data-object-count="${camera.id}">Objects now: —</small></div><div class="camera-actions"><button class="small-action" data-zone-camera="${camera.id}" ${online ? '' : 'disabled title="Start the camera before setting zones"'}>Zones</button><button class="small-action" data-camera-action="${online ? 'stop' : 'start'}" data-camera-id="${camera.id}">${online ? 'Stop' : 'Start'}</button></div></div></article>` }
function alertRow(alert: Alert) { return `<div class="alert-row"><span class="severity-bar ${severityClass(alert.severity)}"></span><div><strong>${escapeHtml(alert.title || alert.event_type || 'Security alert')}</strong><small>${escapeHtml(alert.camera_name || 'Unknown camera')} · ${formatDate(alert.created_at)}</small></div><span class="severity-pill ${severityClass(alert.severity)}">${escapeHtml(alert.severity)}</span></div>` }
function nextCameraId() { const highest = cameras.reduce((current, camera) => { const match = camera.camera_id.match(/^CAM-(\d+)$/i); return match ? Math.max(current, Number(match[1])) : current }, 0); return `CAM-${String(highest + 1).padStart(2, '0')}` }
function camerasView() { return `<div class="view-intro"><div><p class="eyebrow accent">NETWORK INVENTORY</p><p class="lead">Control every source from one calm, legible surface.</p></div><button class="primary-button compact" id="add-camera">+ Add camera</button></div><div class="camera-grid ${cameraLayoutClass()}">${visibleCameras().map(cameraCard).join('') || emptyState('No cameras configured yet.')}</div><dialog class="camera-dialog" id="camera-dialog" aria-labelledby="camera-dialog-title"><form id="camera-form"><div class="dialog-heading"><div><p class="eyebrow accent">CAMERA SETUP</p><h3 id="camera-dialog-title">Connect an RTSP camera</h3></div><button class="dialog-close" type="button" id="close-camera-dialog" aria-label="Close">×</button></div><label>Camera name<input name="name" required maxlength="128" placeholder="Office entrance"></label><label>Camera ID<input name="camera_id" required maxlength="32" value="${nextCameraId()}" pattern="[A-Za-z0-9_\\-]+" title="Use letters, numbers, hyphens, or underscores."></label><label>RTSP stream address<input name="source" required type="text" inputmode="url" autocomplete="off" spellcheck="false" placeholder="rtsp://camera-or-recorder:554/..." pattern="rtsps?://.+" title="Enter an address beginning with rtsp:// or rtsps://."></label><p class="dialog-hint">The address is saved in the app database. If it contains a username or password, anyone with database access may be able to read it. Keep credentials private and don’t share them in chat.</p><label>Location <span class="optional-label">Optional</span><input name="location" maxlength="256" placeholder="Office entrance"></label><div class="dialog-actions"><button class="secondary-button" type="button" id="cancel-camera">Cancel</button><button class="primary-button compact" id="save-camera" type="submit">Add camera</button></div></form></dialog>` }
function alertFeedbackControls(alert: Alert) {
  if (!['FIRE', 'SMOKE', 'SCREEN_FIRE_SUSPECTED'].includes((alert.event_type || '').toUpperCase())) return ''
  if (alert.feedback) {
    const label = alert.feedback === 'correct' ? 'Correct' : 'False alarm'
    return `<small class="feedback-status">Feedback: ${label}</small>`
  }
  return `<input class="alert-note" data-alert-note="${alert.id}" maxlength="500" placeholder="Note (optional)"><div class="alert-feedback-buttons"><button class="row-action" data-alert-feedback="${alert.id}" data-feedback-label="correct">Correct</button><button class="row-action" data-alert-feedback="${alert.id}" data-feedback-label="false_alarm">False alarm</button></div>`
}
function alertsView() { return `<div class="toolbar"><div class="filter-tabs"><button class="filter active">All <span>${alerts.length}</span></button><button class="filter">New <span>${alerts.filter(a => a.status === 'NEW').length}</span></button><button class="filter">Critical <span>${alerts.filter(a => a.severity === 'CRITICAL').length}</span></button></div></div><section class="panel table-panel"><div class="table-heading"><span>Alert</span><span>Camera</span><span>Severity</span><span>Time</span><span>Action</span></div>${alerts.map(alert => `<div class="table-row"><div><strong>${escapeHtml(alert.title || alert.event_type || 'Security alert')}</strong><small>${escapeHtml(alert.description || '')}</small></div><span>${escapeHtml(alert.camera_name || '—')}</span><span class="severity-pill ${severityClass(alert.severity)}">${escapeHtml(alert.severity)}</span><span>${formatDate(alert.created_at)}</span><div class="alert-actions">${alertFeedbackControls(alert)}<button class="row-action" data-alert-id="${alert.id}" ${alert.status !== 'NEW' ? 'disabled' : ''}>${alert.status === 'NEW' ? 'Acknowledge' : alert.status}</button></div></div>`).join('') || emptyState('No alerts match the current filters.')}</section>` }
function eventsView() { return `<section class="panel table-panel"><div class="table-heading event-columns"><span>Event</span><span>Camera</span><span>Severity</span><span>Timestamp</span><span>Status</span></div>${events.map(event => `<div class="table-row event-columns"><div><strong>${escapeHtml(event.event_type)}</strong><small>${escapeHtml(event.description || '')}</small></div><span>${escapeHtml(event.camera_name || '—')}</span><span class="severity-pill ${severityClass(event.severity)}">${escapeHtml(event.severity)}</span><span>${formatDate(event.timestamp)}</span><span class="status-text">${escapeHtml(event.status || 'active')}</span></div>`).join('') || emptyState('No events recorded yet.')}</section>` }
function analyticsView() { const byType = events.reduce<Record<string, number>>((counts, event) => { counts[event.event_type] = (counts[event.event_type] || 0) + 1; return counts }, {}); return `<div class="metric-grid">${metric('Events loaded', String(events.length), '≋', 'neutral')}${metric('Critical events', String(events.filter(event => event.severity === 'CRITICAL').length), '!', 'warning')}${metric('AI inference', `${summary?.avg_inference_ms || 0} ms`, '◌', 'healthy')}${metric('Model status', summary?.model_loaded ? 'Ready' : 'Missing', '◆', summary?.model_loaded ? 'healthy' : 'warning')}</div><div class="content-grid"><section class="panel chart-panel"><div class="panel-heading"><div><p class="eyebrow">EVENT MIX</p><h3>Detection types</h3></div></div><div class="bars">${Object.entries(byType).sort(([, a], [, b]) => b - a).map(([type, count]) => `<div class="bar-row"><span>${escapeHtml(type.replaceAll('_', ' '))}</span><div><i style="width:${Math.max(8, count / Math.max(...Object.values(byType), 1) * 100)}%"></i></div><b>${count}</b></div>`).join('') || emptyState('Analytics will appear after events are recorded.')}</div></section><section class="panel system-panel"><div class="panel-heading"><div><p class="eyebrow">AI ENGINE</p><h3>Readiness</h3></div></div><div class="readiness"><span class="readiness-orb ${summary?.model_loaded ? 'ready' : ''}">${summary?.model_loaded ? '✓' : '!'}</span><strong>${summary?.model_loaded ? 'Model loaded' : 'Model unavailable'}</strong><p>${summary?.model_loaded ? 'Detection services can process active feeds.' : 'Download a YOLO model before starting surveillance.'}</p></div></section></div>` }
function emptyState(message: string) { return `<div class="empty-state">${escapeHtml(message)}</div>` }

function bindZoneButtons() { document.querySelectorAll<HTMLButtonElement>('[data-zone-camera]').forEach(button => button.onclick = () => openZoneEditor(Number(button.dataset.zoneCamera))) }
function bindAlertFeedbackActions() {
  document.querySelectorAll<HTMLButtonElement>('[data-alert-feedback]').forEach(button => {
    button.onclick = async () => {
      const label = button.dataset.feedbackLabel
      const alertId = Number(button.dataset.alertFeedback)
      if ((label !== 'correct' && label !== 'false_alarm') || !Number.isInteger(alertId)) return
      const done = setBusy(button)
      try {
        const note = document.querySelector<HTMLInputElement>(`[data-alert-note="${alertId}"]`)?.value.trim() || null
        await request(`/alerts/${alertId}/feedback`, {
          method: 'PATCH',
          body: JSON.stringify({ label, note }),
        })
        setMessage('Feedback saved')
        await loadData()
      } catch (error) {
        setMessage(error instanceof Error ? error.message : 'Could not save feedback', true)
        done()
      }
    }
  })
}

function zoneEditorMarkup() {
  return `<dialog class="zone-dialog" id="zone-dialog" aria-labelledby="zone-dialog-title"><div class="zone-dialog-content"><div class="dialog-heading"><div><p class="eyebrow accent">PERSON ENTRY ALERTS</p><h3 id="zone-dialog-title">Configure alert zones</h3></div><button class="dialog-close" type="button" id="close-zone-dialog" aria-label="Close">×</button></div><p class="zone-instructions">Drag over the live image to mark a restricted area. A person entering it will create an intrusion alert.</p><div class="zone-stage"><img id="zone-stream" alt="Live camera view for zone setup"><canvas id="zone-canvas" aria-label="Draw a rectangular alert zone by dragging"></canvas></div><div class="zone-draw-actions"><span>Drag to draw one rectangle</span><button class="text-button" type="button" id="clear-zone-draft">Clear drawing</button></div><form id="zone-form"><label>Zone name<input name="name" required maxlength="128" placeholder="Restricted area"></label><div class="dialog-actions"><button class="secondary-button" type="button" id="cancel-zone">Close</button><button class="primary-button compact" id="save-zone" type="submit" disabled>Save alert zone</button></div></form><section class="zone-list-section"><h4>Zones on this camera</h4><div id="zone-list" class="zone-list">${emptyState('Loading zones...')}</div></section></div></dialog>`
}

function openZoneEditor(cameraId: number) {
  let dialog = document.querySelector<HTMLDialogElement>('#zone-dialog')
  if (!dialog) {
    document.body.insertAdjacentHTML('beforeend', zoneEditorMarkup())
    dialog = document.querySelector<HTMLDialogElement>('#zone-dialog')
    bindZoneDialog(dialog)
  }
  const camera = cameras.find(item => item.id === cameraId)
  if (!camera || !dialog) return
  zoneCameraId = cameraId
  cameraZones = []
  zoneDraft = null
  zoneDragStart = null
  const title = dialog.querySelector('#zone-dialog-title')
  if (title) title.textContent = `${camera.name} alert zones`
  const image = dialog.querySelector<HTMLImageElement>('#zone-stream')
  if (image) {
    image.onerror = () => setMessage('Could not load this camera stream. Check that the camera is running.', true)
    image.onload = syncZoneCanvas
    image.src = `${apiRoot}/surveillance/stream/${cameraId}`
  }
  const form = dialog.querySelector<HTMLFormElement>('#zone-form')
  form?.reset()
  const saveButton = dialog.querySelector<HTMLButtonElement>('#save-zone')
  if (saveButton) saveButton.disabled = true
  const list = dialog.querySelector('#zone-list')
  if (list) list.innerHTML = emptyState('Loading zones...')
  drawZoneCanvas()
  if (!dialog.open) dialog.showModal()
  loadCameraZones(cameraId)
}

function bindZoneDialog(dialog: HTMLDialogElement | null) {
  if (!dialog || dialog.dataset.bound) return
  dialog.dataset.bound = 'true'
  const image = dialog.querySelector<HTMLImageElement>('#zone-stream')
  const canvas = dialog.querySelector<HTMLCanvasElement>('#zone-canvas')
  const close = () => dialog.close()
  dialog.querySelector<HTMLButtonElement>('#close-zone-dialog')?.addEventListener('click', close)
  dialog.querySelector<HTMLButtonElement>('#cancel-zone')?.addEventListener('click', close)
  dialog.querySelector<HTMLButtonElement>('#clear-zone-draft')?.addEventListener('click', () => {
    zoneDraft = null
    zoneDragStart = null
    const saveButton = dialog.querySelector<HTMLButtonElement>('#save-zone')
    if (saveButton) saveButton.disabled = true
    drawZoneCanvas()
  })
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close() })
  dialog.addEventListener('close', () => {
    image?.removeAttribute('src')
    zoneCameraId = null
    cameraZones = []
    zoneDraft = null
    zoneDragStart = null
  })
  image?.addEventListener('load', syncZoneCanvas)
  canvas?.addEventListener('pointerdown', event => {
    const point = zonePointFromEvent(event, canvas)
    if (!point) return
    zoneDragStart = point
    zoneDraft = null
    canvas.setPointerCapture(event.pointerId)
    drawZoneCanvas(point)
  })
  canvas?.addEventListener('pointermove', event => {
    if (!zoneDragStart) return
    const point = zonePointFromEvent(event, canvas)
    if (point) drawZoneCanvas(point)
  })
  canvas?.addEventListener('pointerup', event => {
    if (!zoneDragStart) return
    const point = zonePointFromEvent(event, canvas)
    if (!point) return
    const left = Math.min(zoneDragStart.x, point.x)
    const right = Math.max(zoneDragStart.x, point.x)
    const top = Math.min(zoneDragStart.y, point.y)
    const bottom = Math.max(zoneDragStart.y, point.y)
    zoneDraft = right - left >= 0.02 && bottom - top >= 0.02
      ? [{ x: left, y: top }, { x: right, y: top }, { x: right, y: bottom }, { x: left, y: bottom }]
      : null
    zoneDragStart = null
    const saveButton = dialog.querySelector<HTMLButtonElement>('#save-zone')
    if (saveButton) saveButton.disabled = !zoneDraft
    drawZoneCanvas()
  })
  dialog.querySelector('#zone-list')?.addEventListener('click', async event => {
    const button = (event.target as HTMLElement).closest<HTMLButtonElement>('[data-delete-zone]')
    if (!button) return
    const zoneId = Number(button.dataset.deleteZone)
    button.disabled = true
    try {
      await request(`/zones/${zoneId}`, { method: 'DELETE' })
      cameraZones = cameraZones.filter(zone => zone.id !== zoneId)
      renderZoneList()
      setMessage('Alert zone removed')
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not remove alert zone', true)
      button.disabled = false
    }
  })
  dialog.querySelector<HTMLFormElement>('#zone-form')?.addEventListener('submit', async event => {
    event.preventDefault()
    if (zoneCameraId === null || !zoneDraft) return
    const form = event.currentTarget as HTMLFormElement
    const fields = new FormData(form)
    const saveButton = dialog.querySelector<HTMLButtonElement>('#save-zone')
    if (saveButton) { saveButton.disabled = true; saveButton.textContent = 'Saving...' }
    try {
      const zone = await request<Zone>('/zones', { method: 'POST', body: JSON.stringify({ camera_id: zoneCameraId, name: fields.get('name'), zone_type: 'rectangle', coordinates: zoneDraft, enabled: true, rules: ['intrusion'], color: '#ef4444' }) })
      cameraZones.push(zone)
      zoneDraft = null
      form.reset()
      renderZoneList()
      drawZoneCanvas()
      setMessage('Person-entry alert zone saved')
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not save alert zone', true)
    } finally {
      if (saveButton) { saveButton.disabled = !zoneDraft; saveButton.textContent = 'Save alert zone' }
    }
  })
}

function zonePointFromEvent(event: PointerEvent, canvas: HTMLCanvasElement) {
  const rect = canvas.getBoundingClientRect()
  if (!rect.width || !rect.height) return null
  return {
    x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
    y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
  }
}

function syncZoneCanvas() {
  const image = document.querySelector<HTMLImageElement>('#zone-stream')
  const canvas = document.querySelector<HTMLCanvasElement>('#zone-canvas')
  if (!image?.naturalWidth || !canvas) return
  if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight
  }
  drawZoneCanvas()
}

function drawZoneCanvas(cursor?: { x: number; y: number }) {
  const canvas = document.querySelector<HTMLCanvasElement>('#zone-canvas')
  const context = canvas?.getContext('2d')
  if (!canvas || !context) return
  context.clearRect(0, 0, canvas.width, canvas.height)
  if (zoneDraft) {
    drawZonePolygon(context, canvas, zoneDraft)
  } else if (zoneDragStart && cursor) {
    const points = [
      zoneDragStart,
      { x: cursor.x, y: zoneDragStart.y },
      cursor,
      { x: zoneDragStart.x, y: cursor.y },
    ]
    drawZonePolygon(context, canvas, points)
  }
}

function drawZonePolygon(context: CanvasRenderingContext2D, canvas: HTMLCanvasElement, points: { x: number; y: number }[]) {
  if (points.length < 3) return
  context.beginPath()
  context.moveTo(points[0].x * canvas.width, points[0].y * canvas.height)
  points.slice(1).forEach(point => context.lineTo(point.x * canvas.width, point.y * canvas.height))
  context.closePath()
  context.fillStyle = 'rgba(239, 68, 68, 0.24)'
  context.strokeStyle = '#ef4444'
  context.lineWidth = Math.max(2, canvas.width / 320)
  context.fill()
  context.stroke()
}

async function loadCameraZones(cameraId: number) {
  try {
    cameraZones = await request<Zone[]>(`/zones?camera_id=${cameraId}`)
    if (zoneCameraId === cameraId) renderZoneList()
  } catch (error) {
    if (zoneCameraId === cameraId) {
      const list = document.querySelector('#zone-list')
      if (list) list.innerHTML = emptyState('Could not load zones.')
    }
    setMessage(error instanceof Error ? error.message : 'Could not load alert zones', true)
  }
}

function renderZoneList() {
  const list = document.querySelector('#zone-list')
  if (!list) return
  list.innerHTML = cameraZones.map(zone => `<div class="zone-row"><div><strong>${escapeHtml(zone.name)}</strong><small>${zone.rules.includes('intrusion') ? 'Person entry alerts on' : 'No person-entry alert'}</small></div><button class="small-action" type="button" data-delete-zone="${zone.id}">Remove</button></div>`).join('') || emptyState('No alert zones yet. Draw one above.')
}

function startStatusPolling() { if (statusPollTimer !== null) return; void refreshPipelineStatuses(); statusPollTimer = window.setInterval(() => { void refreshPipelineStatuses() }, 2000) }
function stopStatusPolling() { if (statusPollTimer !== null) window.clearInterval(statusPollTimer); statusPollTimer = null }
async function refreshPipelineStatuses() { try { pipelineStatuses = await request<Record<string, PipelineStatus>>('/surveillance/status'); let changed = false; connectingCameras.forEach((until, id) => { if (pipelineStatuses[String(id)]?.is_running || until <= Date.now()) { connectingCameras.delete(id); changed = true } }); if (changed && (activeView === 'cameras' || activeView === 'overview')) renderCurrentView(); else renderLivePersonCounts() } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not load camera status', true) } }
function renderLivePersonCounts() { const total = Object.values(pipelineStatuses).reduce((count, status) => count + (status.is_running ? status.current_person_count : 0), 0); const totalNode = document.querySelector('[data-person-total]'); if (totalNode) totalNode.textContent = String(total); document.querySelectorAll<HTMLElement>('[data-person-count]').forEach(node => { const status = pipelineStatuses[node.dataset.personCount || '']; node.textContent = `People now: ${status?.is_running ? status.current_person_count : '—'}` }); document.querySelectorAll<HTMLElement>('[data-object-count]').forEach(node => { const status = pipelineStatuses[node.dataset.objectCount || '']; const objects = Object.entries(status?.current_object_counts || {}).filter(([, count]) => count > 0).map(([name, count]) => `${name}: ${count}`).join(', '); node.textContent = `Objects now: ${status?.is_running ? objects || 'none' : '—'}` }) }
async function loadData(showToast = false) { try { const [summaryResult, camerasResult, alertsResult, eventsResult, pipelineResult] = await Promise.all([request<Summary>('/analytics/summary'), request<Camera[]>('/cameras'), request<{ items: Alert[] }>('/alerts?page_size=50'), request<{ items: Event[] }>('/events?page_size=50'), request<Record<string, PipelineStatus>>('/surveillance/status')]); summary = summaryResult; cameras = camerasResult; dataLoaded = true; alerts = alertsResult.items; events = eventsResult.items; pipelineStatuses = pipelineResult; renderCurrentView(); renderLivePersonCounts(); const count = alerts.filter(alert => alert.status === 'NEW').length; const alertCount = document.querySelector('[data-count="alerts"]'); if (alertCount) alertCount.textContent = count ? String(count) : ''; if (showToast) setMessage('Control room refreshed') } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not load data', true); if (!dataLoaded) { dataLoaded = true; renderCurrentView() } } }
function bindViewActions() { document.querySelectorAll<HTMLElement>('[data-view-link]').forEach(link => link.onclick = () => { activeView = link.dataset.viewLink || 'overview'; renderShell() }); document.querySelectorAll<HTMLButtonElement>('[data-camera-action]').forEach(button => button.onclick = async () => { const starting = button.dataset.cameraAction === 'start'; const done = setBusy(button, starting ? 'Starting...' : 'Stopping...'); try { await request(`/cameras/${button.dataset.cameraId}/${button.dataset.cameraAction}`, { method: 'POST' }); if (starting) connectingCameras.set(Number(button.dataset.cameraId), Date.now() + 25000); else connectingCameras.delete(Number(button.dataset.cameraId)); await loadData(true) } catch (error) { setMessage(error instanceof Error ? error.message : 'Camera action failed', true); done() } }); document.querySelectorAll<HTMLButtonElement>('[data-alert-id]').forEach(button => button.onclick = async () => { const done = setBusy(button, 'Saving...'); try { await request(`/alerts/${button.dataset.alertId}/acknowledge`, { method: 'PATCH', body: JSON.stringify({}) }); await loadData(true) } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not acknowledge alert', true); done() } }); const dialog = document.querySelector<HTMLDialogElement>('#camera-dialog'); document.querySelector<HTMLButtonElement>('#add-camera')?.addEventListener('click', () => dialog?.showModal()); document.querySelector<HTMLButtonElement>('#close-camera-dialog')?.addEventListener('click', () => dialog?.close()); document.querySelector<HTMLButtonElement>('#cancel-camera')?.addEventListener('click', () => dialog?.close()); dialog?.addEventListener('click', event => { if (event.target === dialog) dialog.close() }); document.querySelector<HTMLFormElement>('#camera-form')?.addEventListener('submit', async event => { event.preventDefault(); const form = event.currentTarget as HTMLFormElement; const fields = new FormData(form); const submit = document.querySelector<HTMLButtonElement>('#save-camera'); if (submit) { submit.disabled = true; submit.textContent = 'Adding...' } try { await request<Camera>('/cameras', { method: 'POST', body: JSON.stringify({ name: fields.get('name'), camera_id: fields.get('camera_id'), source: fields.get('source'), source_type: 'rtsp', location: fields.get('location') || null, enabled: true, detection_enabled: true, tracking_enabled: true }) }); dialog?.close(); setMessage('Camera added. Start it to view the live feed.'); await loadData() } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not add camera', true) } finally { if (submit) { submit.disabled = false; submit.textContent = 'Add camera' } } }) }
function logout() { stopStatusPolling(); stopFireAlarm(); token = null; user = null; localStorage.removeItem('sentinel_token'); localStorage.removeItem('sentinel_user'); loginView() }

document.addEventListener('keydown', event => {
  const target = event.target
  if (event.key.toLowerCase() !== 'q' || event.repeat || !token) return
  if (target instanceof HTMLElement && (target.isContentEditable || target.matches('input, textarea, select'))) return

  const activeCameras = cameras.filter(camera => pipelineStatuses[String(camera.id)]?.is_running)
  if (!activeCameras.length) return

  event.preventDefault()
  void Promise.all(activeCameras.map(camera =>
    request(`/cameras/${camera.id}/stop`, { method: 'POST' })
  )).then(async () => {
    setMessage('All active camera pipelines stopped')
    await loadData()
  }).catch(error => {
    setMessage(error instanceof Error ? error.message : 'Could not stop camera pipelines', true)
  })
})

if (token) { renderShell(); loadData() } else loginView()
