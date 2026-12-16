<script lang="ts">
  import PrivateReference from './PrivateReference.svelte'
  import type { PrivateRow } from '../lib/privateReview'
  import { lacksSegmenter, wordMarkers, wordSlots } from '../lib/privateWords'

  let { row }: { row: PrivateRow } = $props()
  let open = $state(false)
  // A close followed immediately by a reopen can emit one toggle, still open.
  let expansion = $state(0)
  const slots = $derived(wordSlots(row))
  const active = $derived(row.channels?.live_channel)
  const labels = $derived({
    first: 'Original', second: 'Segunda', third: 'Tercera',
    neutral: active === undefined ? 'Activo' : 'Activo · ' + active,
    other_neutral: active === undefined ? 'Otro' : 'Otro · ' + (1 - active),
    peak: 'Pico', hp100: 'Pasaaltos',
  })
</script>

{#snippet reference()}
  {#key [row, row.index, expansion]}
    <PrivateReference {row} {labels} />
  {/key}
{/snippet}

{#if slots.length >= 2}
  <details class="private-words" ontoggle={event => {
    if (event.target !== event.currentTarget) return
    open = event.currentTarget.open
    expansion++
  }}>
    <summary>Comparar palabras · {slots.length} lecturas</summary>
    {#if open}
      <table aria-label="Palabras por lectura de este tramo">
        <thead>
          <tr><th scope="col">Lectura</th><th scope="col">Nexa</th>
            <th scope="col">Verbos y negación</th><th scope="col">Luz o sala</th></tr>
        </thead>
        <tbody>
          {#each slots as slot}
            {@const marks = wordMarkers(row, slot)}
            {#if marks}
              <tr>
                <th scope="row">{labels[slot]}</th>
                <td>
                  {marks.first ? 'Inicio' : marks.names ? 'Luego' : '—'}
                  {#if marks.names > 1}<span>{marks.names} veces</span>{/if}
                </td>
                <td>
                  {#if marks.both}<strong>Ambos sentidos</strong>{/if}
                  <span>{marks.verbs.join(' · ') || '—'}</span>
                  {#if marks.negations.length}<strong class="negative">{marks.negations.join(' · ')}</strong>{/if}
                </td>
                <td>{marks.references.join(' · ') || '—'}</td>
              </tr>
            {/if}
          {/each}
        </tbody>
      </table>
      {#if slots.includes('neutral') || slots.includes('other_neutral') || slots.includes('peak') || slots.includes('hp100')}
        <p>Las lecturas por canal se hicieron sin ajustes. Pico y Pasaaltos se prueban en el canal activo.</p>
      {/if}
      <p>Inicio indica que «Nexa» es la primera palabra. Luego indica que aparece más adelante.
        Solo se incluyen lecturas con texto. El guion indica que no hubo coincidencias con este vocabulario limitado.</p>
      <p class="muted">Se agrupan algunas formas de prender, encender y apagar, con y sin pronombres.
        Se buscan «no», «ni», «nunca», «jamás», «tampoco», «sin», luz, luces, sala y los nombres de las cuatro salas.
        Las citas también cuentan. Las negaciones se muestran sin asignarlas a un verbo.
        Estas palabras no verifican la lectura ni autorizan acciones.</p>
      {@render reference()}
    {/if}
  </details>
{:else if slots.length === 1}
  {@render reference()}
{:else if lacksSegmenter(row)}
  <p class="muted">El navegador no permite separar palabras. No se puede calcular la tasa de error para este tramo.</p>
{/if}

<style>
  details { margin-block-start: .6rem; min-inline-size: 0 }
  summary { cursor: pointer; padding-block: .5rem; min-block-size: 2.5rem }
  table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: .86rem }
  th, td {
    padding: .45rem .25rem; text-align: left; vertical-align: top; border-bottom: 1px solid var(--line);
    overflow-wrap: anywhere; line-height: 1.4
  }
  th:first-child { width: 25% }
  thead th:nth-child(2) { width: 18% }
  thead th:last-child { width: 28% }
  tbody th { font-weight: 600 }
  strong, span { display: block }
  .negative { color: var(--danger) }
  p { margin-block: .5rem; font-size: .86rem }
  @container (max-width: 28rem) {
    table { font-size: .8125rem }
    th, td { padding-inline: .1rem }
  }
</style>
