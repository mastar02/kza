<script lang="ts">
  import { voiceLabel, type PrivatePage } from '../lib/privateReview'

  let { page, busy, load, close }: {
    page: PrivatePage; busy: boolean; load: (before: number) => void; close: () => void
  } = $props()
  const time = new Intl.DateTimeFormat('es-UY', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
  const groups = $derived.by(() => {
    const seen = new Set<number>()
    return page.rows.map(row => {
      const first = row.session !== null && !seen.has(row.session)
      if (row.session !== null) seen.add(row.session)
      return { row, first }
    })
  })
</script>

<section aria-label="Transcripciones privadas" class="review-text">
  <div class="heading-row">
    <h4>Transcripciones privadas</h4>
    <button onclick={close}>Ocultar transcripciones</button>
  </div>
  <p class="muted">Cada charla empieza en Voz 1. Una voz puede quedar sin asignar o separarse por ruido.
    Un pedido admitido puede no haber cambiado ningún dispositivo. Las segundas lecturas son alternativas de reconocimiento.</p>
  <div class="button-row">
    {#if page.older}<button disabled={busy} onclick={() => load(page.older)}>Ver tramos anteriores</button>{/if}
    <button disabled={busy} onclick={() => load(0)}>Ver los más recientes</button>
  </div>
  {#each groups as entry (entry.row.index)}
    {@const row = entry.row}
    {#if entry.first}
      <h5>{row.session === row.index ? 'Inicio de charla' : 'Charla en curso'} · {time.format(row.at)}</h5>
    {/if}
    <article class:attempt={row.kind !== 'conversation'}>
      <header>
        <strong>{voiceLabel(row)}</strong>
        <time datetime={new Date(row.at).toISOString()}>{time.format(row.at)}</time>
        <span>{(row.duration / 1000).toLocaleString('es-UY', { maximumFractionDigits: 1 })} s</span>
        {#if row.kind !== 'conversation'}
          <span class="pill">{row.admitted === null ? 'Sin decisión' : row.admitted ? 'Admitido' : 'Descartado'}</span>
        {:else if row.interrupted}
          <span>Sin continuidad verificada</span>
        {:else if row.continues}
          <span>Continuación</span>
        {/if}
      </header>
      <p>{row.text ?? 'Sin transcripción inicial.'}</p>
      {#if row.alternative && (row.changed || !row.text)}
        <p class="alternative"><strong>Segunda lectura</strong> {row.alternative}</p>
      {:else}
        <small class="muted">{row.check === 'done' ? 'La segunda lectura coincide en palabras.' : row.check === 'pending'
          ? 'Segunda lectura pendiente.' : 'Sin segunda lectura fiable.'}</small>
      {/if}
    </article>
  {/each}
</section>

<style>
  .review-text { margin-block: 1rem; min-width: 0 }
  h4, h5 { font-size: 1rem; margin-block: 1.3rem .65rem }
  article { padding: .85rem 1rem; border-inline-start: 2px solid var(--line); margin: .55rem 0; overflow-wrap: anywhere }
  article.attempt { border: 1px solid var(--line); border-radius: .65rem }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; font-size: .86rem }
  p { margin-block: .45rem; line-height: 1.5; white-space: pre-wrap }
  .alternative { font-size: .92rem }
  .alternative strong { display: block; font-size: .8rem }
</style>
