import { mount, unmount } from 'svelte'
import { describe, expect, it } from 'vitest'
import { channelTotals, privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import wire from './privateReviewWire.json'

const { channels, levels_dbfs: levels } = wire
const measured = { ...channels, levels_dbfs: levels }
const guess = { named: false, intent: 'unknown', target: null, percent: null }
const evaluation = {
  origin: 'ambient', status: 'unavailable', text: null, changed: false, possible_miss: false,
  first: guess, second: null, third: null,
}
const row = {
  room_id: 'test-room', index: 1, session: 1, kind: 'conversation', voice: null, admitted: null,
  at_ms: 50000, duration_ms: 2000, expires_at: 4000, continues: false, interrupted: false,
  text: 'Tramo de prueba', alternative: null, check: 'unavailable', changed: false, older: false, evaluation,
}
const read = (patch: object) => privatePage([{ ...row, ...patch }], 'test-room', 'rev', 0)
const parse = (patch: object) => read({ channels: { ...channels, ...patch } })
const missing = { power_ratio_db: [null, null] }

describe('private per-clip channels', () => {
  it('preserves legacy rows and the shared projection, with no defaults from the room', () => {
    expect(read({}).rows[0]).not.toHaveProperty('channels')
    expect(parse({}).rows[0]?.channels).toEqual(channels)
    expect(parse({ live_channel: 0 }).rows[0]?.channels?.live_channel).toBe(0)
    expect(parse({ voice_frames: 0, ...missing }).rows[0]?.channels?.power_ratio_db).toEqual([null, null])
    expect(parse({ background_frames: 0, ...missing }).rows[0]?.channels?.power_ratio_db).toEqual([null, null])
    expect(parse({ clipped_samples: [0, 1], zero_frames: [25, 1], power_ratio_db: [null, -2.2] })
      .rows[0]?.channels?.power_ratio_db).toEqual([null, -2.2])
  })

  it('accepts exactly the closed failure codes and rejects contradictory usable text', () => {
    for (const reason of wire.failures) {
      const failures = { ...evaluation, second_failure: reason, third_failure: reason }
      expect(read({ channels, evaluation: failures }).rows[0]?.evaluation).toEqual(failures)
      expect(() => read({ alternative: 'Texto', evaluation: { ...failures, second: guess } })).toThrow()
      expect(() => read({ evaluation: { ...failures, text: 'Texto', third: guess } })).toThrow()
    }
  })

  it('permits the rounded S16 extreme on a 12 s clip and nothing above it', () => {
    const edge = { live_channel: 0, frames: 150, voice_frames: 1, background_frames: 149,
      clipped_samples: [1280, 0], zero_frames: [148, 150], power_ratio_db: [143.1, null] }
    expect(read({ duration_ms: 12000, channels: edge }).rows[0]?.channels).toEqual(edge)
    edge.power_ratio_db[0] = 143.2
    expect(() => read({ duration_ms: 12000, channels: edge })).toThrow()
  })

  it('keeps the two absolute levels private and accounts for independent rounding', () => {
    const input = structuredClone(measured)
    const page = read({ channels: input })
    input.levels_dbfs.voice[0] = 0
    expect(page.rows[0]?.channels).toEqual(measured)
    for (const ratio of [23.7, 23.8, 23.9]) {
      const card = { ...measured, power_ratio_db: [ratio, -2.2] }
      expect(parse(card).rows[0]?.channels).toEqual(card)
    }
    expect(() => read({ channels: measured, room_id: 'other' })).toThrow()
    expect(() => read({ channels: measured, expires_at: 86451 })).toThrow()
    expect(() => read({ levels_dbfs: levels })).toThrow()
    expect(() => read({ evaluation: { ...evaluation, levels_dbfs: levels } })).toThrow()
    const { live_channel: _, ...rest } = measured
    expect(channelTotals({ private_mode: true, enabled: true, persistence_failed: false,
      channel_totals: { segments: 1, ...rest } })).toBeNull()
  })

  it('rejects malformed nested objects and incoherent dBFS or ratios', () => {
    for (const bad of [undefined, null, 1, false, {}, [], [levels.voice, levels.background],
      { voice: levels.voice }, { background: levels.background }, { ...levels, energy: [1, 2] },
      { ...levels, voice: [0] }, { ...levels, background: [1, 2, 3] },
      ...[null, undefined, true, '0', NaN, Infinity, -Infinity, -27.61, 0.1, -143.2]
        .map(level => ({ ...levels, voice: [level, -33.6] }))]) {
      expect(() => parse({ levels_dbfs: bad })).toThrow()
    }
    for (const ratio of [null, 23.6, 24.0]) {
      expect(() => parse({ ...measured, power_ratio_db: [ratio, -2.2] })).toThrow()
    }
    expect(() => parse({ ...measured, voice_frames: 0, ...missing })).toThrow()
    expect(() => parse({ ...measured, zero_frames: [12, 1], power_ratio_db: [null, -2.2] })).toThrow()
  })

  it('requires a shared allocation of nonzero frames and near-limit samples', () => {
    const edge = { live_channel: 0, frames: 150, voice_frames: 1, background_frames: 149,
      clipped_samples: [1280, 0], zero_frames: [148, 150], power_ratio_db: [143.1, null],
      levels_dbfs: { voice: [0, null], background: [-143.1, null] } }
    const longest = (patch: object) => read({ duration_ms: 12000, channels: { ...edge, ...patch } })
    expect(longest({}).rows[0]?.channels).toEqual(edge)
    expect(() => longest({ clipped_samples: [1, 0] })).toThrow()
    expect(() => longest({ levels_dbfs: { voice: [0, null], background: [-143.2, null] } })).toThrow()
    expect(() => longest({ levels_dbfs: { voice: [0, null], background: [-10, null] },
      power_ratio_db: [10, null] })).toThrow()
    const quiet = { levels_dbfs: { voice: [null, -33.6], background: [null, -31.4] },
      power_ratio_db: [null, -2.2], clipped_samples: [0, 1] }
    expect(parse({ ...quiet, zero_frames: [20, 1] }).rows[0]?.channels?.levels_dbfs).toEqual(quiet.levels_dbfs)
    expect(() => parse({ ...quiet, zero_frames: [19, 1] })).toThrow()
    const two = (db: number, count: number) => read({ duration_ms: 160, channels: {
      ...edge, frames: 2, background_frames: 1, zero_frames: [0, 2], clipped_samples: [count, 0],
      power_ratio_db: [0, null], levels_dbfs: { voice: [db, null], background: [db, null] },
    } })
    expect(two(-60, 0).rows).toHaveLength(1)
    expect(two(0, 1280).rows).toHaveLength(1)
    expect(() => two(-60, 1)).toThrow()
    expect(() => two(0, 850)).toThrow()
  })

  it('rejects partial, forged or misplaced data, incoherent frames, and impossible ratios', () => {
    for (const value of [undefined, null, [], 0, 'raw',
      ...Object.keys(channels).map(k => Object.fromEntries(Object.entries(channels).filter(([name]) => name !== k)))]) {
      expect(() => read({ channels: value })).toThrow()
    }
    expect(() => read({ evaluation: { ...evaluation, channels } })).toThrow()
    expect(() => read({ channels, duration_ms: 1999 })).toThrow()
    for (const patch of [
      { audio: 'raw' }, { energy: [23, 15] }, { room_id: 'fixture' }, { live_channel: null },
      { live_channel: 2 }, { live_channel: false }, { live_channel: '0' }, { live_channel: 0.4 },
      { frames: 0 }, { frames: 24 }, { frames: 25.1 }, { voice_frames: 18 }, { background_frames: 14 },
      { voice_frames: -1 }, { background_frames: 2.1 }, { zero_frames: [0] }, { zero_frames: [-1, 0] },
      { zero_frames: [0, 26] }, { clipped_samples: [32001, 0] }, { clipped_samples: [0, 30721] },
      { clipped_samples: [32000, 1] },
      { clipped_samples: [0, 0, 0] }, { clipped_samples: [1, null] }, { power_ratio_db: [false, 2] },
      { power_ratio_db: [NaN, 1] }, { power_ratio_db: [0, Infinity] }, { power_ratio_db: [0] },
      { power_ratio_db: [-144, 0] }, { power_ratio_db: [1, 144] }, { power_ratio_db: [1.23, 1] },
      { power_ratio_db: [null, 1] }, { voice_frames: 0 }, { background_frames: 0 },
      { zero_frames: [24, 1] }, { zero_frames: [25, 1], clipped_samples: [0, 1] },
    ]) expect(() => parse(patch)).toThrow()
  })

  it('shows only the affected clip and clears all measurements on unmount', async () => {
    const silent = { ...channels, clipped_samples: [0, 1], zero_frames: [25, 1], power_ratio_db: [null, -2.2] }
    const extreme = { ...channels, frames: 1, voice_frames: 1, background_frames: 0,
      ...missing, zero_frames: [0, 1], clipped_samples: [1280, 0],
      levels_dbfs: { voice: [0, null], background: [null, null] } }
    const page = privatePage([{ ...row, index: 4, channels: extreme, duration_ms: 80 },
      { ...row, index: 3, channels: measured }, { ...row, index: 2, channels: silent }, row],
      'test-room', 'rev', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const cards = target.querySelectorAll('article')
      expect(cards[0]?.querySelector('table')).toBeNull()
      expect(cards[1]?.querySelector('td')?.textContent).toContain('–')
      expect(cards[1]?.textContent).not.toContain('dBFS')
      const visible = cards[2]!
      expect(visible.querySelector('summary')?.textContent).toContain('Canal 1 activo')
      const cells = [...visible.querySelectorAll('td')].map(el => el.textContent)
      expect(cells).toEqual(['23,8', '-2,2', '-27,6', '-33,6', '-51,4', '-31,4',
        '2', '1', '0,0063%', '0,0031%', '0', '1'])
      for (const text of ['25 tramas', '12 con voz', '8 de fondo', '5 intermedias', 'Voz / fondo (dB)',
        'Voz RMS (dBFS)', 'Fondo RMS (dBFS)', 'VAD', '99 %', 'Tramas en cero digital',
        'saturación']) expect(visible.textContent).toContain(text)
      expect(visible.textContent).not.toContain('Muestras saturadas')
      expect(visible.textContent).not.toContain('SNR')
      const edge = [...cards[3]!.querySelectorAll('td')].map(el => el.textContent)
      expect(edge).toEqual(['–', '–', '0,0', 'Cero digital', 'Sin tramas', 'Sin tramas',
        '1280', '0', '100%', '0%', '0', '1'])
      expect(target.querySelector('article button, article a, article form, audio')).toBeNull()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })
})
