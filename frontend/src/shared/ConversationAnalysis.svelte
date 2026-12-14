<script lang="ts">
  import type { VoiceAnalysis } from '../lib/voiceAnalysis'
  import { qualitySignals } from '../lib/voiceAnalysis'
  import type { Sample } from '../lib/media'

  let { page, sample, busy, read, close }: {
    page: VoiceAnalysis
    sample: Sample | null
    busy: boolean
    read: (id: string) => void
    close: () => void
  } = $props()

  const localTime = new Intl.DateTimeFormat('es-UY', { dateStyle: 'short', timeStyle: 'medium' })
</script>

<div class="totals" aria-live="polite">
  <div><strong>{page.groups.length}</strong>Grupos de conversación</div>
  <div><strong>{page.total}</strong>Fragmentos</div>
  <div><strong>{page.patterns}</strong>Patrones anónimos</div>
  <div><strong>{page.repeated}</strong>Patrones repetidos</div>
</div>
<p class="muted">Hasta 50 registros recientes de esta sala. Un grupo puede verse incompleto.
  {#if page.unmarked}{page.unmarked} sin patrón disponible.{/if}
</p>
<details>
  <summary>Cómo interpreta Nexa los grupos</summary>
  <p>Nexa agrupa los fragmentos de una sala con hasta 45 segundos entre los inicios de captura.
    Una pausa, una interrupción del servicio o un borrado pueden afectar lo que ves.</p>
  <p>Un patrón se repite si la agrupación de voz aparece en varios fragmentos de ese grupo.
    La numeración empieza de nuevo en cada grupo. Una voz puede formar varios patrones y dos voces
    superpuestas pueden quedar juntas. Estos números no indican cuántas personas hablaron.</p>
</details>
{#each page.groups as group (group.index)}
  <article class="card">
    <h4>Grupo {group.index}</h4>
    <p class="muted">Fragmentos · {group.fragments.length} &nbsp; Patrones · {group.patterns}
      &nbsp; Repetidos · {group.repeated}</p>
    {#each group.fragments as fragment (fragment.id)}
      <div class="fragment">
        <div>
          <time datetime={new Date(fragment.at).toISOString()}>{localTime.format(fragment.at)}</time>
          <span>{fragment.pattern === null ? 'Sin patrón disponible' :
            fragment.repeats ? 'Patrón ' + fragment.pattern + ' repetido en este grupo' : 'Sin repetición en este grupo'}</span>
        </div>
        {#if sample?.id === fragment.id}
          <button onclick={close}>Cerrar texto</button>
        {:else}
          <button disabled={busy} onclick={() => read(fragment.id)}>Leer</button>
        {/if}
      </div>
      {#if sample?.id === fragment.id && sample.transcript !== null}
        {@const signals = qualitySignals(sample.transcript)}
        <div class="preview" aria-live="polite">
          <p dir="auto">{sample.transcript || 'Sin texto disponible.'}</p>
          {#if signals.length}
            <strong>Para revisar</strong>
            <ul>{#each signals as signal}<li>{signal}</li>{/each}</ul>
          {/if}
          <p class="muted">Vista previa. Los avisos se basan solo en el texto y no miden la precisión del reconocimiento.</p>
        </div>
      {/if}
    {/each}
  </article>
{/each}

<style>
  .totals { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8rem), 1fr)); gap: .8rem; }
  .totals strong { display: block; font-size: 1.65rem; font-variant-numeric: tabular-nums; }
  summary { cursor: pointer; font-weight: 600; }
  .card { margin-top: 1rem; }
  h4 { margin: 0; }
  .fragment { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .5rem;
    padding-block: .6rem; border-top: 1px solid var(--line); }
  .fragment span { display: block; font-size: .92rem; color: var(--muted); }
  time { font-variant-numeric: tabular-nums; }
  .preview { padding-inline-start: 1rem; border-inline-start: .2rem solid var(--accent); overflow-wrap: anywhere; }
</style>
