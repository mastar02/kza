import { mount, unmount } from 'svelte'
import { describe, expect, it } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import wire from './privateReviewWire.json'

const { channels } = wire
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
    const page = privatePage([{ ...row, index: 3, channels }, { ...row, index: 2, channels: silent }, row],
      'test-room', 'rev', 0)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const cards = target.querySelectorAll('article')
      expect(cards[0]?.querySelector('table')).toBeNull()
      expect(cards[1]?.querySelector('td')?.textContent).toContain('–')
      const visible = cards[2]!
      expect(visible.querySelector('summary')?.textContent).toContain('Canal 1 activo')
      const cells = [...visible.querySelectorAll('td')].map(el => el.textContent)
      expect(cells).toEqual(['23,8', '-2,2', '2', '1', '0', '1'])
      for (const text of ['25 tramas', '12 con voz', '8 de fondo', '5 intermedias', 'Voz / fondo (dB)',
        'Muestras saturadas', 'Tramas en cero']) expect(visible.textContent).toContain(text)
      expect(visible.textContent).not.toContain('SNR')
      expect(target.querySelector('article button, article a, article form, audio')).toBeNull()
    } finally {
      await unmount(view)
    }
    expect(target.textContent).toBe('')
  })
})
