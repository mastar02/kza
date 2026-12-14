<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import { Mutation } from '../lib/mutation.svelte'
  import { Resource } from '../lib/resource.svelte'
  import { record, type Session } from '../lib/session'

  let { session, compact = false }: { session: Session; compact?: boolean } = $props()
  const owner = untrack(() => session)
  const path = '/api/admin/command-review'
  const permissions = ['admin:manage']
  const write = new Mutation(owner)
  const status = new Resource(owner, async signal =>
    record(await owner.request(path, { permissions, signal })) ?? null)
  const info = $derived(status.data)
  const known = $derived(!status.error && typeof info?.enabled === 'boolean')
  const active = $derived(known && info?.enabled === true)
  const unsaved = $derived(info?.persistence_failed === true)
  const canEnable = $derived(known && !active && !unsaved && typeof info?.revision === 'string' && info.revision.length > 0)
  const count = (value: unknown) => typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : '–'

  onMount(() => {
    const sync = () => {
      if (document.visibilityState === 'visible' && !write.busy && owner.can('admin:manage')) void status.load(true)
    }
    void status.load()
    const timer = window.setInterval(sync, 20_000)
    window.addEventListener('focus', sync)
    return () => {
      window.removeEventListener('focus', sync)
      window.clearInterval(timer)
      write.destroy()
      status.destroy()
    }
  })

  function change(enabled: boolean) {
    if (write.busy || !owner.can('admin:manage')) return
    if (enabled && (!canEnable || !window.confirm(
      '¿Todas las personas que usan estas salas aceptan guardar pedidos de casa cifrados en KZA hasta 24 horas? Incluye órdenes de luz con sala explícita que se reconocen como «Next up» y que Home Assistant confirma. Nexa comparará los pedidos y podrá volver a interpretar una consulta de estado dudosa. Ambas tareas se hacen en KZA, sin repetir acciones.'
    ))) return
    const body = enabled
      ? { enabled, expected_revision: info?.revision, consent_confirmed: true }
      : { enabled }
    status.clear()
    void write.run(path, { method: 'POST', permissions, body }, () => status.load(), response => {
      const next = record(response)
      if (next?.persistence_failed === true) return 'No se pudo guardar la preferencia. Revisá el estado antes de reiniciar.'
      if (next?.enabled !== enabled) return 'Cambio sin confirmar. Volvé a consultar el estado.'
      if (!enabled && next.retained === 0) return 'Revisión pausada. Se borraron los audios de revisión.'
      return enabled ? 'Revisión local activada.' : 'Revisá el estado de los audios.'
    })
  }
</script>

<div class:card={!compact} class:compact aria-label="Revisión local de pedidos" role="group">
  {#if !compact}<h2>Revisión de pedidos de voz</h2>{/if}
  <div class="button-row">
    <span class="pill" class:active>{unsaved ? 'Pausa sin guardar' : active ? 'Revisión local activa' : known ? 'Revisión en pausa' : 'Revisión sin verificar'}</span>
    {#if active || !known || unsaved}
      <button disabled={write.busy} onclick={() => change(false)}>Pausar y borrar audios</button>
    {/if}
    {#if !compact}
      {#if canEnable}
        <button disabled={write.busy || status.busy} onclick={() => change(true)}>Activar revisión</button>
      {/if}
      <button disabled={write.busy || status.busy} onclick={() => status.load(true)}>Actualizar revisión</button>
    {/if}
  </div>
  {#if write.feedback}<p role="status">{write.feedback}</p>{/if}
  {#if status.error}<p role="alert" class="error">{status.error}</p>{/if}
  {#if unsaved}
    <p class="error" role="alert">La revisión está suspendida ahora. Podría reactivarse al reiniciar. Volvé a pausar y verificá el resultado.</p>
  {/if}
  {#if compact}
    <p class="muted">
      {active ? 'Si hay visitas, pausá la revisión.' : 'La revisión se configura en Acceso y sistema.'}
      Los micrófonos y la memoria ambiental se controlan aparte.
    </p>
  {:else}
    <p>En las {count(info?.rooms)} salas se comparan pedidos de casa reconocidos con «Nexa».
      Si el nombre se reconoce como «Next up», solo se incluyen órdenes de encendido o apagado de luz con sala explícita y confirmación de Home Assistant.
      El audio se cifra en memoria de KZA. Se borra al pausar, reiniciar o cumplir {count(info?.max_hours)} horas.</p>
    {#if active}
      <div class="metrics">
        <div><strong>{count(info?.retained)} / {count(info?.capacity)}</strong><span>Pedidos guardados</span></div>
        <div><strong>{count(info?.compared)}</strong><span>Comparados dos veces</span></div>
        <div><strong>{count(info?.preferred_padding_ms)} ms</strong><span>{typeof info?.compared === 'number' && info.compared >= 4 ? 'Margen de segunda lectura' : 'Margen inicial'}</span></div>
      </div>
      <p class="muted">
        Coincidencias con la lectura original · {count(info?.matches_160)} con 160 ms y {count(info?.matches_320)} con 320 ms.
        Comparaciones incompletas · {count(info?.errors)}.
      </p>
      <p class="muted">
        Desde que se activó la revisión quedaron fuera
        {count(info?.skipped_unverified)} por inicio sin verificar y
        {count(info?.skipped_boundary)} por posible audio anterior al permiso.
        La orden se procesa por separado.
      </p>
    {/if}
    <p class="muted">La revisión activa permite una segunda lectura local de consultas de estado dudosas. Al pausar se detienen tanto la comparación como la segunda lectura.
      Si hay visitas, pausá la revisión. Los micrófonos y la memoria ambiental se controlan aparte.</p>
  {/if}
</div>

<style>
  .compact { margin: 0 0 1rem; border-left: 2px solid var(--line); padding-left: .85rem }
  .compact p { font-size: .88rem; margin: .42rem 0 0 }
  .pill:not(.active) { color: var(--muted) }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); gap: .9rem; margin: 1rem 0 }
  .metrics strong { display: block; font-size: 1.15rem; font-variant-numeric: tabular-nums }
  .metrics span { font-size: .84rem; color: var(--muted) }
</style>
