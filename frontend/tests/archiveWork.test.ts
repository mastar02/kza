import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { archiveWork } from '../src/lib/archiveWork'
import { Session } from '../src/lib/session'
import CommandReview from '../src/nexo/CommandReview.svelte'
import { clickButton, identity, json, transport } from './helpers'

const retained = {
  rows: 4, completed: 1, completed_with_trials: 1, any_pending: 2, any_failed: 2,
  recheck_pending: 1, recheck_failed: 1, comparison_pending: 1, comparison_failed: 1,
  trials_eligible: 3, trials_pending: 2, trials_completed: 1, trials_failed: 1,
}
const empty = Object.fromEntries(Object.keys(retained).map(key => [key, 0]))
const work = { retained, expired: empty, evicted: { ...empty, rows: 7, completed: 7 } }
const live = {
  enabled: true, private_mode: true, persistence_failed: false,
  saved_requests: 3, saved_segments: 1, archive_evicted: 7,
  rechecked: 2, recheck_failed: 1, recheck_changed: 0, comparison_completed: 2,
  comparison_failed: 1, comparison_changed: 0, possible_wake_misses: 0,
  archive_work: work,
}

describe('local review coverage', () => {
  it('reports counts of segments, separating exits and retaining explicit zeroes', () => {
    const lines = archiveWork(live)
    expect(lines?.map(line => line.counts)).toEqual([
      [4, 7, 0], [1, 7, 0], [2, 0, 0], [2, 0, 0], [3, 0, 0], [1, 0, 0], [2, 0, 0],
    ])
  })

  it('suppresses absent, stale, saturated or impossible diagnostics', () => {
    for (const fields of [
      { enabled: false }, { private_mode: false }, { persistence_failed: true },
      { archive_work: undefined }, { archive_work: { ...work, expired: {} } },
      { archive_evicted: 0 }, { comparison_changed: 3 }, { saved_segments: 2 }, { rechecked: '2' },
      { persistence_failed: undefined }, { recheck_changed: 3 },
      { archive_work: { ...work, retained: { ...retained, comparison_pending: 0 } } },
    ]) expect(archiveWork({ ...live, ...fields })).toBeNull()
    for (const fields of [
      { any_pending: 1 }, { any_failed: 4 }, { completed: 0.5 }, { trials_failed: -1 },
      { trials_pending: undefined }, { rows: 0xffff_ffff },
      { trials_eligible: 5 }, { trials_completed: 2 }, { completed_with_trials: 2 },
      { completed: 5 }, { trials_pending: 0 },
    ]) {
      const bad = { ...retained, ...fields }
      for (const group of ['retained', 'expired', 'evicted']) {
        expect(archiveWork({ ...live, archive_evicted: group === 'evicted' ? bad.rows : 7,
          archive_work: { ...work, [group]: bad } })).toBeNull()
      }
    }
  })

  it('accepts disjoint pending and failed series as well as overlapping ones', () => {
    const data = { ...work, retained: { ...retained, trials_eligible: 4 } }
    expect(archiveWork({ ...live, archive_work: data })?.[4]?.counts).toEqual([4, 0, 0])
  })

  it('redacts the table on pause and does not require it to erase data', async () => {
    const who = identity(['admin:manage'], 'operator')
    let state = live
    const session = new Session(transport((path, options) => {
      if (path === '/api/admin/auth/whoami') return who()
      expect(path).toBe('/api/admin/command-review')
      if (options.method === 'POST') {
        expect(JSON.parse(String(options.body))).toEqual({ enabled: false })
        state = { ...live, enabled: false, saved_requests: 0, saved_segments: 0 }
      }
      return json(state)
    }))
    await session.start()
    const target = document.createElement('div')
    const mounted = mount(CommandReview, { target, props: { session } })
    const table = () => target.querySelector('table[aria-label="Cobertura de la revisión local"]')
    try {
      await vi.waitFor(() => expect(table()).not.toBeNull())
      expect(table()?.querySelectorAll('tbody tr')).toHaveLength(7)
      expect([...table()!.querySelectorAll('tbody tr:first-child td')].map(td => td.textContent)).toEqual(['4', '7', '0'])
      state = { ...live, archive_evicted: 6 }
      clickButton(target, 'Actualizar revisión')
      await vi.waitFor(() => expect(table()).toBeNull())
      await vi.waitFor(() => expect(target.textContent).toContain('Eliminados por espacio · 6'))
      expect(target.textContent).toContain('No se pudo verificar cuántos tramos')
      clickButton(target, 'Pausar y borrar audios')
      await vi.waitFor(() => expect(target.textContent).toContain('Modo visitas'))
      expect(table()).toBeNull()
      expect(target.textContent).not.toContain('No se pudo verificar cuántos tramos')
    } finally {
      await unmount(mounted)
      session.dispose()
    }
  })
})
