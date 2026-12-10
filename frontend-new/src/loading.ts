import './loading.css'

/** Marks a button as busy (spinner + optional new label). Returns a function that restores it. */
export function setBusy(button: HTMLButtonElement, label?: string): () => void {
  const original = button.textContent
  button.classList.add('is-busy')
  button.disabled = true
  if (label) button.textContent = label
  return () => {
    button.classList.remove('is-busy')
    button.disabled = false
    if (label) button.textContent = original
  }
}

export function loadingSkeleton(): string {
  return '<div class="loading-skeleton" aria-busy="true" aria-label="Loading"><i></i><i></i><i></i></div>'
}
