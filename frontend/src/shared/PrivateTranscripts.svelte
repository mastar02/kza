<script lang="ts">
  import { describeGuess, voiceLabel, type Guess, type PrivatePage } from '../lib/privateReview'

  let { page, busy, load, close }: {
    page: PrivatePage; busy: boolean; load: (before: number) => void; close: () => void
  } = $props()
  const score = new Intl.NumberFormat('es-UY', { minimumFractionDigits: 3, maximumFractionDigits: 3 })
  const peak = (value: number, end: number) =>
    value === 0 ? 'Sin pico' : (value < 0.001 ? 'Menos de 0,001' : score.format(value)) + ' a los ' + end + ' ms'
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

{#snippet reading(title: string, value: string | null, guess: Guess | null, changed: boolean, empty: string)}
  <div class="reading">
    <strong>{title}</strong>
    {#if value !== null && guess}
      <p dir="auto">{value}</p>
      <small class="muted">{describeGuess(guess)}</small>
      {#if changed}<small class="change">Difiere de la original</small>{/if}
    {:else}
      <small class="muted">{empty}</small>
    {/if}
  </div>
{/snippet}

<section aria-label="Transcripciones privadas" class="review-text">
  <div class="heading-row">
    <h4>Transcripciones privadas</h4>
    <button onclick={close}>Ocultar transcripciones</button>
  </div>
  <p class="muted">Las voces se numeran desde 1 en cada charla. El ruido puede separar una misma voz o dejarla sin asignar.</p>
  <p class="muted">La gramática local simula la intención y el destino de cada lectura. Esta comparación no verifica permisos,
    no ejecuta pedidos ni confirma cambios en la casa. Un pedido admitido también puede fallar.</p>
  <div class="button-row">
    {#if page.older}<button disabled={busy} onclick={() => load(page.older)}>Ver tramos anteriores</button>{/if}
    <button disabled={busy} onclick={() => load(0)}>Ver los más recientes</button>
  </div>
  {#each groups as entry (entry.row.index)}
    {@const row = entry.row}
    {@const evaluation = row.evaluation}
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
      {#if evaluation.possible_miss}
        <p class="notice"><strong>Posible activación perdida.</strong> Se leyó «Nexa» al inicio sin un intento simultáneo
          en ninguna sala. Puede ser una mención durante la charla.</p>
      {/if}
      {#if evaluation.replay}
        {@const r = evaluation.replay}
        <details>
          <summary>Detección de «Nexa» en el mismo recorte</summary>
          <p>Máximo del detector principal · {peak(r.primary_peak, r.primary_ms)}</p>
          <p>Máximo del candidato P12 · {peak(r.probe_peak, r.probe_ms)}</p>
          <p>Ambos vuelven a empezar en silencio y reciben 800 ms de silencio al final.
            El tiempo indica el fin del primer bloque de 80 ms que alcanzó el máximo.
            Los puntajes tienen escalas distintas. Esta prueba local no activa pedidos.</p>
        </details>
      {/if}
      <div class="comparison">
        {@render reading('Lectura original', row.text, evaluation.first, false, 'Sin transcripción inicial.')}
        {@render reading('Segunda lectura · ajuste local', row.alternative, evaluation.second, row.changed,
          row.check === 'pending' ? 'Segunda lectura pendiente.' : 'Sin segunda lectura fiable.')}
        {@render reading('Tercera lectura · Whisper large-v3 en CPU', evaluation.text, evaluation.third, evaluation.changed,
          evaluation.status === 'pending' ? 'Tercera lectura pendiente.' : 'Sin tercera lectura fiable.')}
      </div>
    </article>
  {/each}
</section>

<style>
  .review-text { margin-block: 1rem; min-width: 0; container-type: inline-size }
  h4, h5 { font-size: 1rem; margin-block: 1.3rem .65rem }
  article { padding: .85rem 1rem; border-inline-start: 2px solid var(--line); margin: .55rem 0; overflow-wrap: anywhere }
  article.attempt { border: 1px solid var(--line); border-radius: .65rem }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; font-size: .86rem }
  p { margin-block: .45rem; line-height: 1.5 }
  .notice { padding: .5rem .75rem; background: var(--raised); border-radius: .4rem; font-size: .9rem }
  .comparison { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; margin-top: .75rem }
  .reading { border-top: 1px solid var(--line); padding-top: .55rem; min-width: 0 }
  .reading strong, small { display: block; font-size: .84rem }
  .reading p { white-space: pre-wrap }
  small { margin-top: .3rem }
  .change { color: var(--accent) }
  @container (max-width: 42rem) {
    .comparison { grid-template-columns: minmax(0, 1fr) }
  }
</style>
