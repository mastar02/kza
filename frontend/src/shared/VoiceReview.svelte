<script lang="ts">
  import { onMount, tick, untrack } from 'svelte'
  import ConversationAnalysis from './ConversationAnalysis.svelte'
  import PrivateTranscripts from './PrivateTranscripts.svelte'
  import { assertPublicCaptures, privatePage, type PrivatePage } from '../lib/privateReview'
  import { analysisFrom, type VoiceAnalysis } from '../lib/voiceAnalysis'
  import { Resource, rows, text } from '../lib/resource.svelte'
  import { SampleMedia, fingerprint, mediaRetired, sampleFrom } from '../lib/media'
  import type { Sample } from '../lib/media'
  import { ReceiptSocket } from '../lib/ws'
  import type { StreamStatus } from '../lib/ws'
  import { messageFor, record } from '../lib/session'
  import type { Session } from '../lib/session'

  let { session }: { session: Session } = $props()
  const permissions = ['voices:read', 'voices:review']
  const analysisPermissions = [...permissions, 'admin:manage']
  const privatePermissions = [...analysisPermissions, 'conversations:read']
  const canReadPrivate = $derived(session.can(...privatePermissions, 'home:read'))
  let transcripts = $state.raw<PrivatePage | null>(null)
  // The socket owns expiry, retirement and acknowledgements. Do not
  // project even a single frame until the revision is checked again.
  let stagedPage: PrivatePage | null = null
  let privateRequest = $state(false)
  let generation = 0
  const canAnalyze = $derived(session.can(...analysisPermissions, 'home:read'))
  const rooms = new Resource(untrack(() => session), async signal =>
    rows(await session.request('/api/home/catalog', { permissions: ['home:read'], signal }), 'rooms').flatMap(item =>
      typeof item.room_id === 'string' && /^[\w.:-]{1,128}$/.test(item.room_id)
        ? [{ id: item.room_id, name: text(item.name, item.room_id) }] : []))
  let analyzing = $state(false)
  let room = $state('')
  let analysis = $state.raw<VoiceAnalysis | null>(null)
  let requested = $state(false)
  type Profile = { id: string; name: string; revision: number }
  type Capture = { id: string; room: string | null; seconds: number | null; review: boolean }
  const profileId = /^(?:[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/
  const media = new SampleMedia()
  let profileRows = $state.raw<Profile[]>([])
  let captureRows = $state.raw<Capture[]>([])
  let sample = $state.raw<Sample | null>(null)
  let player = $state<HTMLDivElement>()
  let status = $state<StreamStatus>('connecting')
  let error = $state('')
  let busy = $state(false)
  let changing = $state(false)
  let selected = $state<string[]>([])
  let profileName = $state('')
  let client: ReceiptSocket | undefined

  function profiles(items: readonly unknown[]): Profile[] {
    assertPublicCaptures(items)
    return items.map(item => {
      const row = record(item)
      if (typeof row?.id !== 'string' || !profileId.test(row.id) || typeof row.name !== 'string' ||
          !row.name.trim() || row.name.length > 64 || typeof row.revision !== 'number' ||
          !Number.isSafeInteger(row.revision) || row.revision < 1) throw new Error('Invalid profile')
      return { id: row.id, name: row.name, revision: row.revision }
    })
  }

  function captures(items: readonly unknown[]): Capture[] {
    assertPublicCaptures(items)
    return items.map(item => {
      const row = record(item)
      const id = typeof row?.id === 'string' ? row.id
        : typeof row?.capture_id === 'string' ? row.capture_id
        : typeof row?.fingerprint_id === 'string' ? row.fingerprint_id : null
      if (!id || !fingerprint.test(id)) throw new Error('Invalid capture')
      const seconds = typeof row?.duration_s === 'number' && Number.isFinite(row.duration_s) && row.duration_s > 0
        ? row.duration_s : null
      const review = typeof row?.review_available === 'boolean' ? row.review_available : false
      return { id, room: typeof row?.room_id === 'string' ? row.room_id : null, seconds, review }
    })
  }

  function clearSample() {
    media.clear()
    sample?.audio?.fill(0)
    sample = null
  }

  onMount(() => {
    client = new ReceiptSocket(session, '/ws/voices', {
      status(value) {
        status = value
        if (value === 'ready' && !analyzing) void refresh()
      },
      changed(channel, data) {
        if (channel === 'voices:review') {
          clearSample()
          sample = data as Sample | null
        } else if (channel === 'voices:profiles') {
          profileRows = data as Profile[] ?? []
        } else if (channel === 'voices:captures') {
          const isPrivate = record(data)?.private === true
          stagedPage = analyzing && isPrivate && privateRequest ? data as PrivatePage : null
          transcripts = null
          analysis = analyzing && !isPrivate ? data as VoiceAnalysis | null : null
          captureRows = !analyzing && Array.isArray(data) ? data as Capture[] : []
          selected = []
          profileName = ''
          if (!data) client?.discard('voices:review')
        }
      },
      cleared() {
        clearSample()
        rooms.clear()
        room = ''
        generation++
        stagedPage = null
        transcripts = null
        privateRequest = false
        analysis = null
        requested = false
        selected = []
        profileName = ''
        error = ''
      },
      async committed() { await tick(); await mediaRetired() },
    })
    const expire = () => {
      client?.expire()
      if (!document.hidden) return
      if (analyzing) {
        chooseRoom('')
        rooms.clear()
      } else client?.discard('voices:review')
    }
    const notice = typeof BroadcastChannel !== 'undefined' ? new BroadcastChannel('nexa-review-pause') : null
    const clearPrivate = () => { if (privateRequest || transcripts) chooseRoom('') }
    if (notice) notice.onmessage = clearPrivate
    let checking = false
    const verify = async () => {
      const open = transcripts
      if (!open || checking) return
      checking = true
      try {
        const active = await privateRevision()
        if (open === transcripts && active !== open.revision) clearPrivate()
      } catch {
        if (open === transcripts) {
          clearPrivate()
          error = 'Se ocultaron las transcripciones porque no se pudo verificar el acceso. Volvé a elegir una sala.'
        }
      }
      finally { checking = false }
    }
    const reviewTimer = window.setInterval(verify, 3000)
    window.addEventListener('pagehide', clearPrivate)
    document.addEventListener('visibilitychange', expire)
    window.addEventListener('focus', expire)
    return () => {
      generation++
      stagedPage = null
      notice?.close()
      window.clearInterval(reviewTimer)
      window.removeEventListener('pagehide', clearPrivate)
      rooms.destroy()
      client?.stop()
      client = undefined
      document.removeEventListener('visibilitychange', expire)
      window.removeEventListener('focus', expire)
    }
  })

  function chooseRoom(id: string) {
    generation++
    privateRequest = false
    stagedPage = null
    transcripts = null
    client?.discard('voices:captures')
    room = id
    requested = false
    error = ''
  }

  function toggleAnalysis() {
    if (!client?.ready || changing || busy || (!analyzing && !canAnalyze)) return
    client.discard('voices:profiles')
    chooseRoom('')
    analyzing = !analyzing
    if (analyzing) void rooms.load()
    else { rooms.clear(); void refresh() }
  }

  async function privateRevision() {
    const info = record(await session.request('/api/admin/command-review', {
      permissions: privatePermissions, verifyIdentity: true, signal: AbortSignal.timeout(2500),
    }))
    return info?.enabled === true && info.private_mode === true && info.persistence_failed === false &&
      typeof info.revision === 'string' && info.revision.length > 0 ? info.revision : null
  }

  async function loadPrivate(before = 0) {
    const target = room
    if (!client?.ready || document.hidden || busy || changing || !analyzing || !canReadPrivate ||
        !rooms.data?.some(item => item.id === target)) return
    const prior = transcripts?.revision
    chooseRoom(target)
    const epoch = generation
    privateRequest = true
    busy = true
    try {
      const revision = await privateRevision()
      if (epoch !== generation || !client?.ready || document.hidden || !canReadPrivate) return
      if (!revision || (before > 0 && prior !== revision)) {
        error = 'No hay una revisión privada activa para esta consulta. Revisá Acceso y sistema.'
        return
      }
      await client.read('voices:captures', '/api/voices/captures/query', {
        permissions: privatePermissions, method: 'POST', verifyIdentity: true,
        body: { view: 'private_review', room_id: target, revision, before,
          ambient_signals: true, signal_windows: true, paired_windows: true, rate_replay: true,
          quality_reasons: true, channel_timing: true, trial_voice: true, turn_signals: true, voice_bounds: true },
      }, items => {
        if (epoch !== generation || !canReadPrivate || document.hidden) throw new Error('Review closed')
        return privatePage(items, target, revision, before)
      })
      if (epoch !== generation || !client?.ready) return
      if (stagedPage) {
        // Another device can pause or renew review while the body is
        // in transit. A local BroadcastChannel cannot report that change.
        const current = await privateRevision()
        if (epoch !== generation || !client?.ready) return
        client.expire()
        if (!stagedPage || document.hidden || !canReadPrivate || current !== revision) {
          chooseRoom('')
          error = 'La revisión cambió o venció. Volvé a elegir una sala.'
          return
        }
        transcripts = stagedPage
        stagedPage = null
      }
      // A null snapshot has the same public status as an already
      // retired page. Neither can be mounted or used for pagination.
      requested = true
    } catch (failure) {
      if (epoch === generation && client?.ready) {
        client.discard('voices:captures')
        error = messageFor(failure)
      }
    } finally {
      if (epoch === generation) {
        stagedPage = null
        privateRequest = false
      }
      busy = false
    }
  }

  async function analyze() {
    const target = room
    if (!client?.ready || document.hidden || busy || changing || !canAnalyze || !analyzing ||
        !rooms.data?.some(item => item.id === target)) return
    chooseRoom(target)
    busy = true
    try {
      await client.read('voices:captures', '/api/voices/captures/query', {
        permissions: analysisPermissions, method: 'POST', verifyIdentity: true,
        body: { view: 'analysis', room_id: target, limit: 50 },
      }, items => {
        assertPublicCaptures(items)
        return analysisFrom(items, target)
      })
      requested = room === target && client?.ready === true
    } catch (failure) { if (client?.ready) error = messageFor(failure) }
    finally { busy = false }
  }

  async function refresh() {
    if (!client?.ready || changing || analyzing) return
    error = ''
    busy = true
    try {
      await Promise.all([
        client.read('voices:profiles', '/api/voices/profiles', { permissions }, profiles),
        client.read('voices:captures', '/api/voices/captures/query', { permissions, method: 'POST',
          body: { limit: 50 } }, captures),
      ])
    } catch (failure) { if (client?.ready) error = messageFor(failure) }
    finally { busy = false }
  }

  async function review(id: string, format: 'text' | 'audio') {
    if (!client?.ready || busy || changing || document.hidden) return
    if (analyzing) {
      if (!canAnalyze || format !== 'text' || analysis?.room !== room ||
          !analysis.groups.some(group => group.fragments.some(row => row.id === id))) return
    } else if (!captureRows.some(row => row.id === id && (format === 'text' || row.review))) return
    client.discard('voices:review')
    busy = true
    error = ''
    try {
      const suffix = analyzing ? '?view=analysis&room_id=' + encodeURIComponent(room) : ''
      await client.read('voices:review', '/api/voices/captures/' + id + (format === 'audio' ? '/review' : '/transcript') + suffix,
        { permissions: analyzing ? analysisPermissions : permissions, verifyIdentity: analyzing },
        items => {
          assertPublicCaptures(items)
          return sampleFrom(items, id, format)
        })
    } catch (failure) { if (client?.ready) error = messageFor(failure) }
    finally { busy = false }
  }

  async function change(path: string, method: 'POST' | 'DELETE', body: unknown) {
    if (!client?.ready || busy || changing || analyzing) return
    changing = true
    for (const channel of ['voices:profiles', 'voices:captures', 'voices:review'] as const) client.discard(channel)
    await tick()
    await mediaRetired()
    try {
      if (!client?.ready || !await session.revalidate() || !client?.ready) return
      await session.request(path, { permissions, method, body })
    } catch (failure) {
      if (client?.ready) error = messageFor(failure)
    } finally {
      changing = false
      if (client?.ready) {
        const previousError = error
        await refresh()
        if (previousError && !error) error = previousError
      }
    }
  }

  function confirmVoice(event: SubmitEvent) {
    event.preventDefault()
    const name = profileName.trim()
    if (selected.length < 3 || selected.length > 32 || !name ||
        !selected.every(id => captureRows.some(row => row.id === id))) return
    void change('/api/voices/profiles', 'POST', { fingerprint_ids: [...selected], name, request_id: crypto.randomUUID() })
  }
</script>

<section>
  <div class="heading-row">
    <h2>Revisión de voces</h2>
    <div class="button-row">
      {#if canAnalyze}
        <button disabled={status !== 'ready' || busy || changing} onclick={toggleAnalysis}>
          {analyzing ? 'Volver a perfiles' : 'Analizar conversaciones'}
        </button>
      {/if}
      {#if !analyzing}
        <button disabled={status !== 'ready' || busy || changing} onclick={refresh}>Actualizar voces</button>
      {/if}
    </div>
  </div>
  {#if status !== 'ready'}<p role="status">{status === 'connecting' ? 'Conectando revisión de voces…' : 'Canal de voces desconectado.'}</p>{/if}
  {#if error}<p class="error" role="alert">{error}</p>{/if}
  {#if analyzing}
    <article class="card">
      <h3>Conversaciones por sala</h3>
      <p>Consultá solo registros con consentimiento. Los patrones son anónimos y no identifican personas.
        El texto se carga al pedirlo. Consultar grupos muestra la captura habitual y Leer transcripciones privadas abre los tramos cifrados de la revisión actual.</p>
      <div class="inline-form">
        <label>Sala para analizar
          <select value={room} disabled={rooms.busy || status !== 'ready'} onchange={event => chooseRoom(event.currentTarget.value)}>
            <option value="">Elegí una sala</option>
            {#each rooms.data ?? [] as item (item.id)}<option value={item.id}>{item.name}</option>{/each}
          </select>
        </label>
        <button class="primary" disabled={!room || busy || status !== 'ready'} onclick={analyze}>Consultar grupos</button>
        {#if canReadPrivate}
          <button disabled={!room || busy || status !== 'ready'} onclick={() => loadPrivate()}>Leer transcripciones privadas</button>
        {/if}
        {#if room}<button onclick={() => chooseRoom('')}>Limpiar vista</button>{/if}
      </div>
      {#if rooms.error}
        <p class="error" role="alert">{rooms.error}</p>
        <button onclick={() => rooms.load()}>Volver a buscar salas</button>
      {:else if !rooms.data && !rooms.busy}
        <button disabled={status !== 'ready'} onclick={() => rooms.load()}>Buscar salas</button>
      {:else if rooms.data?.length === 0}
        <p class="muted">Sin salas disponibles.</p>
      {/if}
      {#if transcripts && canReadPrivate && transcripts.room === room}
        <PrivateTranscripts page={transcripts} {busy} load={loadPrivate} close={() => chooseRoom(room)} />
      {:else if analysis}
        <ConversationAnalysis page={analysis} {sample} {busy} read={id => review(id, 'text')}
          close={() => client?.discard('voices:review')} />
      {:else if requested && !error && !busy}
        <p role="status">Sin registros visibles. Podés consultar de nuevo si la vista venció.</p>
      {/if}
    </article>
  {:else}
  <div class="grid">
    <article class="card">
      <h3>Perfiles de voz</h3>
      <ul>
        {#each profileRows as profile (profile.id)}
          <li>{profile.name}
            <button class="danger" disabled={busy || changing} onclick={() => {
              if (window.confirm('¿Eliminar este perfil de voz?')) void change('/api/voices/profiles/' + profile.id,
                'DELETE', { expected_revision: profile.revision })
            }}>Eliminar perfil</button>
          </li>
        {:else}<li class="muted">Sin perfiles vigentes.</li>{/each}
      </ul>
    </article>
    <article class="card">
      <h3>Capturas vigentes</h3>
      <ul>
        {#each captureRows as capture, index (capture.id)}
          <li>
            <label class="capture-choice"><input type="checkbox" bind:group={selected} value={capture.id} disabled={changing} />
              Captura {index + 1}{capture.seconds !== null ? ' · ' + capture.seconds.toFixed(1) + ' s' : ''}{capture.room ? ' · ' + capture.room : ''}
            </label>
            <button disabled={busy || changing} onclick={() => review(capture.id, 'text')}>Leer</button>
            {#if capture.review}<button disabled={busy || changing} onclick={() => review(capture.id, 'audio')}>Consultar audio</button>{/if}
          </li>
        {:else}<li class="muted">Sin capturas vigentes.</li>{/each}
      </ul>
      {#if selected.length >= 3}
        <form class="inline-form" onsubmit={confirmVoice}>
          <label>Nombre del perfil de voz <input bind:value={profileName} required maxlength="64" /></label>
          <button disabled={busy || changing || selected.length > 32}>Confirmar perfil</button>
        </form>
      {/if}
    </article>
  </div>
  {#if sample}
    <article class="card">
      <div class="heading-row"><h3>Muestra de voz</h3><button onclick={() => client?.discard('voices:review')}>Cerrar muestra</button></div>
      {#if sample.transcript}<p>{sample.transcript}</p>{/if}
      {#if sample.audio}
        <div bind:this={player}></div>
        <button onclick={() => { if (player && sample?.audio && client?.ready) media.play(player, sample.audio) }}>Reproducir</button>
      {/if}
    </article>
  {/if}
  {/if}
</section>

<style>
  .capture-choice { display: flex; flex-direction: row; align-items: center; }
  .capture-choice input { min-block-size: 1.2rem; }
</style>
