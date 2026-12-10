// Desktop/phone notifications for alarms, so they are seen when the dashboard tab is in the background.
// Uses the browser Notification API: works while the tab is open (even hidden); not a push service.

const baseTitle = document.title
let flashTimer: number | null = null

export function notificationsSupported() {
  return 'Notification' in window
}

export function notificationsEnabled() {
  return notificationsSupported() && Notification.permission === 'granted'
}

export async function enableNotifications(): Promise<boolean> {
  if (!notificationsSupported()) return false
  if (Notification.permission === 'granted') return true
  if (Notification.permission === 'denied') return false
  return (await Notification.requestPermission()) === 'granted'
}

function pageInBackground() {
  return document.hidden || !document.hasFocus()
}

export function stopTitleFlash() {
  if (flashTimer !== null) window.clearInterval(flashTimer)
  flashTimer = null
  document.title = baseTitle
}

function startTitleFlash(text: string) {
  if (flashTimer !== null) return
  let on = false
  flashTimer = window.setInterval(() => {
    on = !on
    document.title = on ? `⚠ ${text}` : baseTitle
    if (!pageInBackground()) stopTitleFlash()
  }, 800)
}

/** Shows a system notification (and flashes the tab title) when the page is not in front. */
export function notifyAlarm(title: string, body: string) {
  if (!pageInBackground()) return
  startTitleFlash(title)
  if (!notificationsEnabled()) return
  try {
    const notification = new Notification(title, { body, requireInteraction: true, tag: 'sentinelai-alarm' })
    notification.onclick = () => { window.focus(); notification.close() }
  } catch { /* some mobile browsers only allow notifications through a service worker */ }
}

window.addEventListener('focus', stopTitleFlash)
document.addEventListener('visibilitychange', () => { if (!document.hidden) stopTitleFlash() })
