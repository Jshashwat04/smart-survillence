import './missed-fire.css'

type CameraOption = { id: number; name: string }
type Capture = { sample: string; width: number; height: number; image: string }
type Kind = 'fire' | 'smoke'
type Box = { kind: Kind; x1: number; y1: number; x2: number; y2: number }
type Request = <T>(path: string, options?: RequestInit) => Promise<T>

type Options = {
  cameras: CameraOption[]
  request: Request
  notify: (message: string, isError?: boolean) => void
}

const MIN_BOX = 0.004
let overlay: HTMLElement | null = null

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text) node.textContent = text
  return node
}

export function openMissedFire({ cameras, request, notify }: Options) {
  if (overlay) return
  if (!cameras.length) {
    notify('Start a camera first, then report the missed fire.', true)
    return
  }

  let capture: Capture | null = null
  let image: HTMLImageElement | null = null
  let boxes: Box[] = []
  let draft: Box | null = null
  let kind: Kind = 'fire'
  let busy = false

  overlay = el('div', 'mf-overlay')
  const dialog = el('div', 'mf-dialog')
  dialog.setAttribute('role', 'dialog')
  dialog.setAttribute('aria-label', 'Report a missed fire')
  overlay.appendChild(dialog)

  const title = el('h3', undefined, 'Report a missed fire')
  const help = el('p', 'mf-help', 'This is a still taken when you pressed the button. Drag a box around the fire or smoke the system did not alert on.')
  const cameraRow = el('div', 'mf-row')
  const cameraSelect = el('select')
  cameras.forEach(camera => {
    const option = el('option', undefined, camera.name)
    option.value = String(camera.id)
    cameraSelect.appendChild(option)
  })
  const recapture = el('button', 'mf-secondary', 'Take a new picture')
  if (cameras.length > 1) cameraRow.appendChild(cameraSelect)
  cameraRow.appendChild(recapture)

  const canvas = el('canvas', 'mf-canvas')
  const status = el('p', 'mf-status', 'Capturing...')

  const kindRow = el('div', 'mf-row')
  const kindFire = el('button', 'mf-kind active', 'Fire')
  const kindSmoke = el('button', 'mf-kind', 'Smoke')
  const undo = el('button', 'mf-secondary', 'Undo last box')
  kindRow.append(kindFire, kindSmoke, undo)

  const note = el('input', 'mf-note')
  note.type = 'text'
  note.maxLength = 500
  note.placeholder = 'Note (optional): e.g. lighter, 1 m away'

  const actions = el('div', 'mf-row mf-actions')
  const cancel = el('button', 'mf-secondary', 'Cancel')
  const save = el('button', 'mf-primary', 'Save missed fire')
  save.disabled = true
  actions.append(cancel, save)

  dialog.append(title, help, cameraRow, canvas, status, kindRow, note, actions)
  document.body.appendChild(overlay)

  function redraw() {
    const ctx = canvas.getContext('2d')
    if (!ctx || !image || !capture) return
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height)
    const all = draft ? [...boxes, draft] : boxes
    for (const box of all) {
      const x = Math.min(box.x1, box.x2) * canvas.width
      const y = Math.min(box.y1, box.y2) * canvas.height
      const w = Math.abs(box.x2 - box.x1) * canvas.width
      const h = Math.abs(box.y2 - box.y1) * canvas.height
      ctx.lineWidth = 2
      ctx.strokeStyle = box.kind === 'fire' ? '#ff4d2e' : '#c9c9c9'
      ctx.strokeRect(x, y, w, h)
      ctx.fillStyle = ctx.strokeStyle
      ctx.font = '12px sans-serif'
      ctx.fillText(box.kind.toUpperCase(), x + 3, Math.max(12, y - 4))
    }
    save.disabled = busy || boxes.length === 0
    undo.disabled = boxes.length === 0
    status.textContent = boxes.length
      ? `${boxes.length} box${boxes.length > 1 ? 'es' : ''} drawn.`
      : 'Drag on the picture to draw a box.'
  }

  async function discardPending() {
    if (!capture) return
    const sample = capture.sample
    capture = null
    try { await request(`/feedback/missed-fire/${sample}`, { method: 'DELETE' }) } catch { /* nothing to clean up */ }
  }

  async function takePicture() {
    busy = true
    save.disabled = true
    status.textContent = 'Capturing...'
    boxes = []
    draft = null
    await discardPending()
    try {
      const result = await request<Capture>('/feedback/missed-fire/capture', {
        method: 'POST',
        body: JSON.stringify({ camera_id: Number(cameraSelect.value) }),
      })
      const loaded = new Image()
      await new Promise<void>((resolve, reject) => {
        loaded.onload = () => resolve()
        loaded.onerror = () => reject(new Error('Could not show the captured picture'))
        loaded.src = result.image
      })
      capture = result
      image = loaded
      canvas.width = result.width
      canvas.height = result.height
    } catch (error) {
      status.textContent = error instanceof Error ? error.message : 'Could not capture the picture'
    } finally {
      busy = false
      redraw()
    }
  }

  function pointer(event: PointerEvent) {
    const rect = canvas.getBoundingClientRect()
    return {
      x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    }
  }

  canvas.onpointerdown = event => {
    if (!capture || busy) return
    canvas.setPointerCapture(event.pointerId)
    const p = pointer(event)
    draft = { kind, x1: p.x, y1: p.y, x2: p.x, y2: p.y }
  }
  canvas.onpointermove = event => {
    if (!draft) return
    const p = pointer(event)
    draft.x2 = p.x
    draft.y2 = p.y
    redraw()
  }
  canvas.onpointerup = () => {
    if (!draft) return
    const done = draft
    draft = null
    if (Math.abs(done.x2 - done.x1) >= MIN_BOX && Math.abs(done.y2 - done.y1) >= MIN_BOX) boxes.push(done)
    redraw()
  }

  function chooseKind(next: Kind) {
    kind = next
    kindFire.classList.toggle('active', next === 'fire')
    kindSmoke.classList.toggle('active', next === 'smoke')
  }
  kindFire.onclick = () => chooseKind('fire')
  kindSmoke.onclick = () => chooseKind('smoke')
  undo.onclick = () => { boxes.pop(); redraw() }
  recapture.onclick = () => { void takePicture() }
  cameraSelect.onchange = () => { void takePicture() }

  function close() {
    overlay?.remove()
    overlay = null
  }
  cancel.onclick = async () => { await discardPending(); close() }
  overlay.onclick = event => { if (event.target === overlay) void cancel.onclick?.(event) }

  save.onclick = async () => {
    if (!capture || !boxes.length) return
    busy = true
    save.disabled = true
    try {
      await request(`/feedback/missed-fire/${capture.sample}`, {
        method: 'POST',
        body: JSON.stringify({
          camera_id: Number(cameraSelect.value),
          boxes: boxes.map(box => ({
            kind: box.kind,
            x1: Math.min(box.x1, box.x2),
            y1: Math.min(box.y1, box.y2),
            x2: Math.max(box.x1, box.x2),
            y2: Math.max(box.y1, box.y2),
          })),
          note: note.value.trim() || null,
        }),
      })
      capture = null // saved: keep the file
      notify('Missed fire saved for training')
      close()
    } catch (error) {
      busy = false
      status.textContent = error instanceof Error ? error.message : 'Could not save'
      redraw()
    }
  }

  void takePicture()
}
