<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import CommandReview from './CommandReview.svelte'
  import { Resource, rows, text } from '../lib/resource.svelte'
  import { messageFor, record } from '../lib/session'
  import type { Session } from '../lib/session'
  import { audioStatus, elapsedLabel, receiptLabel, canControl, catalogFrom, catalogNotice, commandFor, controlFor, loadHomeAssets, readReceipt, submitAction } from '../lib/home'
  import type { ActionReceipt, Entity, Operation } from '../lib/home'
  import { parseHousePlan } from './house-plan'
  import Model from './Model.svelte'

  let { session }: { session: Session } = $props()
  const ownerSession = untrack(() => session)
  let roomId = $state<string | null>(null)
  let view = $state<'rooms' | 'model'>('rooms')
  let userToggledView = $state(false)
  let modelFailed = $state(false)
  let now = $state(Date.now())
  let feedback = $state('')
  let activeEntity = $state<string | null>(null)
  let receipts = $state<Record<string, ActionReceipt>>({})
  let reviews = $state<Record<string, { request: string; checked: boolean }>>({})
  const receiptTimers = new Map<string, ReturnType<typeof setTimeout>>()
  const canReadMics = $derived(session.can('home:read', 'diagnostics:read'))
  const catalog = new Resource(ownerSession, async signal =>
    catalogFrom(await session.request('/api/home/catalog', { permissions: ['home:read'], signal })))
  const assets = new Resource(ownerSession, signal => loadHomeAssets(session, signal))
  const microphones = new Resource(ownerSession, async signal => ({
    requestedAt: Date.now(),
    snapshot: await session.request('/api/home/microphones', { permissions: ['home:read', 'diagnostics:read'], signal }),
    receivedAt: Date.now(),
  }))
  const room = $derived(catalog.data?.rooms.find(item => item.id === roomId) ?? catalog.data?.rooms[0] ?? null)
  const devices = $derived(catalog.data?.entities.filter(entity => room?.entityIds.includes(entity.id)) ?? [])
  const others = $derived(catalog.data?.entities.filter(entity =>
    !catalog.data?.rooms.some(item => item.entityIds.includes(entity.id))) ?? [])
  const notice = $derived(catalog.data ? catalogNotice(catalog.data, now) : '')
  const audioExpired = $derived(microphones.data !== null && now - microphones.data.receivedAt >= 12_000)
  const microphoneRows = $derived(rows(microphones.data?.snapshot, 'microphones').map(mic => ({
    name: text(mic.room_name ?? mic.product ?? mic.room_id, 'Micrófono'),
    ...audioStatus(mic, audioExpired, microphones.data
      ? Math.max(now, microphones.data.receivedAt) - microphones.data.requestedAt : 0),
  })))
  const voiceDisconnected = $derived(!audioExpired &&
    record(microphones.data?.snapshot)?.command_subscribers === 0 && microphoneRows.some(room => !room.muted))
  let owned = true

  $effect(() => {
    if (!userToggledView && !modelFailed && assets.data?.model && parseHousePlan(assets.data.plan)) {
      view = 'model'
    }
  })

  onMount(() => {
    void catalog.load()
    void assets.load()
    if (canReadMics) void microphones.load()
    const unregister = session.onPurge(clear)
    const clock = setInterval(() => { now = Date.now() }, 1000)
    const poll = setInterval(() => {
      void catalog.load(true)
      if (canReadMics) void microphones.load(true)
    }, 5000)
    return () => {
      owned = false
      unregister()
      clear()
      clearInterval(clock)
      clearInterval(poll)
      catalog.destroy()
      microphones.destroy()
      assets.destroy()
    }
  })

  function clear() {
    for (const timer of receiptTimers.values()) clearTimeout(timer)
    receiptTimers.clear()
    receipts = {}
    reviews = {}
    feedback = ''
    activeEntity = null
    roomId = null
    view = 'rooms'
    userToggledView = false
  }

  function deviceState(entity: Entity) {
    if (!entity.available) return 'No disponible'
    if (entity.domain !== 'nexa_room') return entity.state || 'Sin estado'
    if (entity.state === 'on') return 'Todo encendido'
    if (entity.state === 'off') return 'Todo apagado'
    return entity.state === 'mixed' ? 'Estado mixto' : 'Sin verificar'
  }

  function fallback() {
    modelFailed = true
    view = 'rooms'
    assets.clear()
  }

  function selectView(next: 'rooms' | 'model') {
    userToggledView = true
    view = next
  }

  function waiting(receipt: ActionReceipt | undefined) {
    if (!receipt) return false
    if (receipt.status === 'in_progress') return true
    if (receipt.status !== 'uncertain' && receipt.status !== 'missing') return false
    const review = reviews[receipt.entity_id]
    return review?.request !== receipt.request_id || !review.checked
  }

  // Only a person can resolve an unknown physical outcome. Keep the original
  // receipt visible and never turn acknowledgement into a new command.
  function checkedDevice(receipt: ActionReceipt) {
    const id = receipt.entity_id
    if (activeEntity || receipts[id]?.request_id !== receipt.request_id ||
      reviews[id]?.request !== receipt.request_id || !['missing', 'uncertain'].includes(receipt.status)) return
    reviews[id] = { request: receipt.request_id, checked: true }
    void catalog.load(true)
  }

  function currentControlValue(entity: Entity, operation: Operation): string {
    switch (operation) {
      case 'brightness': return entity.brightnessPct !== null ? String(entity.brightnessPct) : ''
      case 'color_temp_kelvin': return entity.colorTempKelvin !== null ? String(entity.colorTempKelvin) : ''
      case 'set_temperature': return entity.temperature !== null ? String(entity.temperature) : ''
      case 'set_hvac_mode': return entity.state || ''
      case 'set_cover_position': return entity.position !== null ? String(entity.position) : ''
      default: return ''
    }
  }

  function telemetryBadges(entity: Entity): string[] {
    const badges: string[] = []
    if (entity.brightnessPct !== null && entity.state === 'on') badges.push(`${entity.brightnessPct}%`)
    if (entity.colorTempKelvin !== null && entity.state === 'on') badges.push(`${entity.colorTempKelvin} K`)
    if (entity.currentTemperature !== null) badges.push(`Actual ${entity.currentTemperature} °C`)
    if (entity.temperature !== null) badges.push(`Objetivo ${entity.temperature} °C`)
    if (entity.currentHumidity !== null) badges.push(`${entity.currentHumidity}% HR`)
    if (entity.hvacAction && entity.hvacAction !== 'off') badges.push(entity.hvacAction)
    if (entity.position !== null) badges.push(`${entity.position}%`)
    return badges
  }

  // Reconcile by ID only. Never repeat the POST, including after a lost response.
  function showReceipt(receipt: ActionReceipt, attempt = 0) {
    const id = receipt.entity_id
    clearTimeout(receiptTimers.get(id))
    receiptTimers.delete(id)
    receipts[id] = receipt
    delete reviews[id]
    if (!waiting(receipt)) return
    if (attempt >= 3) {
      if (receipt.status !== 'in_progress') reviews[id] = { request: receipt.request_id, checked: false }
      return
    }
    receiptTimers.set(id, setTimeout(async () => {
      receiptTimers.delete(id)
      if (!owned || !session.can('home:read') || receipts[id]?.request_id !== receipt.request_id) return
      try {
        const next = await readReceipt(session, receipt)
        if (!owned || !session.can('home:read') || receipts[id]?.request_id !== receipt.request_id || !waiting(receipts[id])) return
        showReceipt(next, attempt + 1)
        if (!waiting(next)) void catalog.load(true)
      } catch (error) {
        if (owned && session.can('home:read')) feedback = messageFor(error)
      }
    }, 750 * 2 ** attempt))
  }

  async function run(entity: Entity, operation: Operation, raw?: string) {
    if (!catalog.data || activeEntity || waiting(receipts[entity.id])) return
    const cmd = commandFor(entity, operation, raw)
    if (!cmd) { feedback = 'Ingresá un valor dentro de los límites del dispositivo.'; return }
    activeEntity = entity.id
    feedback = ''
    try {
      const result = await submitAction(session, catalog.data, entity, cmd)
      if (owned && session.can('home:read')) {
        showReceipt(result)
        await catalog.load(true)
      }
    } catch (error) {
      if (owned && session.can('home:read')) feedback = messageFor(error)
    } finally {
      if (owned) activeEntity = null
    }
  }

  async function reconcile(receipt: ActionReceipt) {
    if (activeEntity) return
    activeEntity = receipt.entity_id
    try {
      const next = await readReceipt(session, receipt)
      if (owned && session.can('home:read')) {
        if (receipts[receipt.entity_id]?.request_id !== receipt.request_id || !waiting(receipts[receipt.entity_id])) return
        showReceipt(next)
        await catalog.load(true)
      }
    } catch (error) {
      if (owned && session.can('home:read')) feedback = messageFor(error)
    } finally {
      if (owned) activeEntity = null
    }
  }
</script>

{#snippet deviceCards(items: Entity[])}
  <div class="grid">
    {#each items as entity (entity.id)}
      {@const receipt = receipts[entity.id]}
      {@const badges = telemetryBadges(entity)}
      <article class="card">
        <div class="heading-row">
          <h3>{entity.name}</h3>
          <span class="pill">{deviceState(entity)}</span>
        </div>
        {#if entity.domain === 'nexa_room'}
          <p>Al encender, primero se prenden las luces y después se activa Cosmos. Al apagar, se detiene Cosmos antes de apagar las luces.</p>
        {/if}
        {#if badges.length}
          <p class="muted telemetry">{badges.join(' · ')}</p>
        {/if}
        {#if entity.voiceExample && session.can('home:control')}
          <p class="muted">Por voz · «{entity.voiceExample}»</p>
        {/if}
        {#each entity.capabilities as operation (operation)}
          {@const control = controlFor(entity, operation)}
          {@const disabled = !catalog.data || !canControl(session, catalog.data, entity, operation, now) ||
            activeEntity !== null || waiting(receipt)}
          {@const initialValue = currentControlValue(entity, operation)}
          {#if control && session.can('home:control')}
            {#if control.kind === 'button'}
              <button {disabled} onclick={() => run(entity, operation)}>{control.label}</button>
            {:else}
              <form class="inline-form" onsubmit={event => {
                event.preventDefault()
                const value = new FormData(event.currentTarget).get('value')
                if (typeof value === 'string') void run(entity, operation, value)
              }}>
                <label>{control.label}
                  {#if control.kind === 'select'}
                    <select name="value" value={initialValue} required {disabled}>
                      {#if operation === 'rgb_color'}<option value="" disabled>Elegí un color</option>{/if}
                      {#each control.options as option}<option value={option}>{option}</option>{/each}
                    </select>
                  {:else}
                    <input type="number" name="value" value={initialValue} min={control.min} max={control.max} step={control.step} required {disabled} />
                  {/if}
                </label>
                <button {disabled}>Aplicar</button>
              </form>
            {/if}
          {/if}
        {/each}
        {#if receipt}
          <p role="status">{receiptLabel(receipt)}</p>
          {#if receipt.effects?.length && (receipt.status === 'partial' || entity.domain === 'scene' || receipt.effects.length > 1)}
            <details>
              <summary>Resultado por dispositivo</summary>
              <ul>{#each receipt.effects as effect}<li>{effect}</li>{/each}</ul>
            </details>
          {/if}
          {#if waiting(receipt)}
            <button disabled={activeEntity !== null} onclick={() => reconcile(receipt)}>Consultar recibo</button>
            {#if reviews[entity.id]?.request === receipt.request_id}
              <p>Se agotaron las consultas automáticas. Revisá el dispositivo antes de enviar otra orden.</p>
              <button disabled={activeEntity !== null} onclick={() => checkedDevice(receipt)}>Ya revisé el dispositivo</button>
            {/if}
          {:else if reviews[entity.id]?.checked}
            <p class="muted">Revisión manual registrada en esta vista. La orden anterior sigue sin confirmar.</p>
          {/if}
        {/if}
      </article>
    {:else}
      <p class="muted">No hay dispositivos en esta selección.</p>
    {/each}
  </div>
{/snippet}

<section aria-labelledby="home-title">
  <div class="heading-row">
    <h1 id="home-title">Casa</h1>
    <div class="button-row">
      {#if assets.data?.model && !modelFailed}
        <button aria-pressed={view === 'rooms'} onclick={() => selectView('rooms')}>Habitaciones</button>
        <button aria-pressed={view === 'model'} onclick={() => selectView('model')}>Vista 3D</button>
      {/if}
      <button disabled={catalog.busy} onclick={() => catalog.load(true)}>Actualizar</button>
    </div>
  </div>
  {#if session.can('admin:manage')}<CommandReview {session} compact />{/if}
  {#if catalog.error}<p class="error" role="alert">{catalog.error}</p>{/if}
  {#if catalog.data && notice}
    <div class="card sync-notice" role="status">
      <strong>{notice}</strong>
      {#if catalog.data.consecutiveFailures > 0}
        <p class="muted">
          Intentos fallidos consecutivos · {catalog.data.consecutiveFailures}
          {#if catalog.data.snapshotAgeMs !== null}
            · Última lectura hace {elapsedLabel(catalog.data.snapshotAgeMs)}
          {/if}
        </p>
      {/if}
    </div>
  {/if}
  {#if feedback}<p class="error" role="alert">{feedback}</p>{/if}
  {#if view === 'model' && assets.data?.model}
    <Model
      model={assets.data.model}
      plan={assets.data.plan}
      catalog={catalog.data ?? null}
      selectedRoomId={room?.id ?? null}
      onSelectRoom={id => { roomId = id }}
      {session}
      {fallback}
    />
  {:else if modelFailed}
    <p class="muted">El visor 3D no está disponible.</p>
  {/if}
  {#if catalog.data}
    <nav class="button-row room-nav" aria-label="Habitaciones">
      {#each catalog.data.rooms as item (item.id)}
        <button aria-pressed={item.id === room?.id} onclick={() => roomId = item.id}>{item.name}</button>
      {/each}
    </nav>
    {#if room}
      <div class="heading-row">
        <h2>{room.name}</h2>
        <div class="button-row">
          {#if room.temperature !== null}<span class="pill">{room.temperature} °C</span>{/if}
          {#if room.humidity !== null}<span class="pill">{room.humidity}% HR</span>{/if}
        </div>
      </div>
      {@render deviceCards(devices)}
    {/if}
    {#if others.length}
      <h2>Otros dispositivos</h2>
      {@render deviceCards(others)}
    {/if}
  {:else if catalog.busy}
    <p role="status">Consultando la casa…</p>
  {/if}
</section>

{#if canReadMics}
  <section aria-labelledby="mic-title">
    <h2 id="mic-title">Micrófonos</h2>
    {#if microphones.error}<p class="error" role="alert">{microphones.error}</p>{/if}
    {#if audioExpired}<p class="error" role="status">No se actualiza el diagnóstico de audio.</p>{/if}
    {#if voiceDisconnected}
      <p class="error" role="alert">El canal de voz no tiene receptores. Nexa no está recibiendo pedidos de los micrófonos.</p>
    {/if}
    <div class="grid">
      {#each microphoneRows as mic}
        <article class="card">
          <h3>{mic.name}</h3>
          <dl>
            <div><dt>Captura</dt><dd class:error={mic.inputFault}>{mic.input}</dd></div>
            <div><dt>Salida de voz</dt><dd class:error={mic.outputFault}>{mic.output}</dd></div>
            {#if mic.age !== null}
              <div><dt>Antigüedad al consultar</dt><dd>{mic.age}</dd></div>
            {/if}
            {#if mic.recoveries}
              <div><dt>Reconexiones de captura</dt><dd>{mic.recoveries}</dd></div>
            {/if}
            {#if mic.failures}
              <div><dt>Fallos de salida</dt><dd>{mic.failures}</dd></div>
            {/if}
            {#if mic.retries}
              <div><dt>Reintentos de apertura</dt><dd>{mic.retries}</dd></div>
            {/if}
          </dl>
          {#if mic.activity.length || mic.blockedFrames.length || mic.peak}
            <details>
              <summary>Actividad de voz</summary>
              {#if mic.peak}
                <div class="wake-peak">
                  <strong>Pico de activación · 15 s</strong>
                  <div class="wake-track" aria-hidden="true">
                    <span style:width={mic.peak.score * 100 + '%'}></span>
                    <i style:left={mic.peak.threshold * 100 + '%'}></i>
                  </div>
                  <div class="wake-values"><span>Pico ≈ {mic.peak.scoreText}</span><span>Umbral ≈ {mic.peak.thresholdText}</span></div>
                  <p>{mic.peak.reached ? 'Alcanzó el umbral' : 'Por debajo del umbral'}</p>
                  <p class="muted">Una voz o un ruido pueden alcanzar el umbral. Mirá si aumentaron las activaciones.</p>
                </div>
              {/if}
              <p class="muted">Desde el inicio del servicio de audio. Una activación puede no producir una orden.</p>
              <dl>
                {#each mic.activity as item}
                  <div><dt>{item.label}</dt><dd class:error={item.lost}>{item.count}</dd></div>
                {/each}
              </dl>
              {#if mic.blockedFrames.length}
                <p class="muted">Bloques de 80 ms que alcanzaron el umbral y se filtraron antes de activar Nexa. Una misma frase o un ruido pueden sumar varios bloques.</p>
                <dl>
                  {#each mic.blockedFrames as item}
                    <div><dt>{item.label}</dt><dd>{item.count}</dd></div>
                  {/each}
                </dl>
              {/if}
            </details>
          {/if}
        </article>
      {:else}
        <p class="muted">{microphones.busy ? 'Consultando micrófonos…' : 'Sin micrófonos observados.'}</p>
      {/each}
    </div>
  </section>
{/if}

<style>
  .wake-peak { background: var(--raised); border-radius: .6rem; margin-block: .7rem; padding: .8rem; }
  .wake-track { position: relative; height: .5rem; background: var(--line); border-radius: 1rem; margin-block: .9rem .65rem; }
  .wake-track span { display: block; height: 100%; background: var(--accent); border-radius: inherit; }
  .wake-track i { position: absolute; top: -.3rem; bottom: -.3rem; width: 2px; transform: translateX(-50%); background: var(--text); box-shadow: 0 0 0 1px var(--panel); }
  .wake-values { display: flex; flex-wrap: wrap; gap: .15rem .6rem; justify-content: space-between; font-variant-numeric: tabular-nums; font-size: .9rem; }
  .wake-peak p { margin: .4rem 0 0; font-size: .9rem; }
  .sync-notice { margin-block: 0 1rem; }
  .sync-notice p { margin-bottom: 0; }
  .room-nav { margin-block: 0 1rem; }
  .telemetry { margin-block: 0 .6rem; font-size: .9rem; }
</style>
