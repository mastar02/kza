import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { privatePage, simulatedOutcome, type Guess } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const slots = ['neutral', 'other_neutral', 'peak', 'hp100'] as const
const done = (text: string, intent: Guess['intent'], target: Guess['target'], percent: number | null = null) =>
  ({ status: 'done', text, guess: { named: true, intent, target, percent } })
const deskOn = done('Nexa, prendé el escritorio', 'room_on', 'escritorio')
const deskOff = done('Nexa, apagá el escritorio', 'room_off', 'escritorio')
const lampOff = done('Nexa, apagá la luz del escritorio', 'light_off', 'escritorio')
const local = done('Nexa, prendé la luz', 'light_on', 'living')
const blocked = done('Nexa, no apagues la luz', 'blocked', null)
const direct = {
  ...sample, room_id: 'living', channels: wire.channels, text: local.text,
  evaluation: { ...sample.evaluation, status: 'unavailable', first: local.guess },
  signal_trials: { neutral: deskOn, other_neutral: deskOff, peak: lampOff, hp100: local },
}
const { other_neutral: _, ...active } = direct.signal_trials
const page = (item: object) => privatePage([item], 'living', 'test', 0)
const row = (item: object) => page(item).rows[0]!
const inspect = (other_neutral: unknown) => row({ ...direct, signal_trials: { ...active, other_neutral } })
const card = (frames: number, live: number, silent?: number) => ({
  live_channel: live, frames, voice_frames: 0, background_frames: 0,
  power_ratio_db: [null, null], clipped_samples: [0, 0],
  zero_frames: [0, 1].map(k => k === silent ? frames : frames - 1),
})
const outcomes = [
  'Se encendería el grupo de luces del escritorio y después se activaría Cosmos.',
  'Se detendría Cosmos y después se apagaría el grupo de luces del escritorio.',
  'Se apagaría el grupo de luces del escritorio. Cosmos seguiría igual.',
  'Se encendería la luz del living.',
]

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('hypothetical signal trials within one direct crop', () => {
  it('keeps opposite readings separate under either channel assignment and any original admission', () => {
    for (const live_channel of [0, 1]) {
      for (const admitted of [true, false, null]) {
        const item = row({ ...direct, admitted, channels: { ...wire.channels, live_channel } })
        expect(slots.map(key => simulatedOutcome(item, key))).toEqual(outcomes)
        expect(simulatedOutcome(item, 'first')).toBe(outcomes[3])
      }
    }
    const empty = row({ ...direct, text: null, evaluation: { ...direct.evaluation, first: null, primary_status: 'empty' } })
    expect(slots.map(key => simulatedOutcome(empty, key))).toEqual(outcomes)
    expect(simulatedOutcome(empty, 'first')).toBeNull()
  })

  it('accepts whole 1 and 87 frame crops but no missing or inconsistent geometry', () => {
    for (const frames of [1, 87]) {
      const item = row({ ...direct, duration_ms: frames * 80, channels: card(frames, 1) })
      expect(slots.map(key => simulatedOutcome(item, key))).toEqual(outcomes)
      for (const patch of [{ duration: item.duration + 1 }, { interrupted: true }, { continues: true },
        { session: 1 }, { voice: 1 }, { evaluation: { ...item.evaluation, possible_miss: true } }]) {
        for (const key of slots) expect(simulatedOutcome({ ...item, ...patch }, key)).toBeNull()
      }
    }
  })

  it('abstains only on the digitally silent channel, without borrowing VAD or discarding its diagnosis', () => {
    for (const live of [0, 1]) {
      for (const silent of [0, 1]) {
        const item = row({ ...direct, channels: card(25, live, silent) })
        const expected = outcomes.map((value, i) => (i === 1 ? 1 - live : live) === silent ? null : value)
        expect(slots.map(key => simulatedOutcome(item, key))).toEqual(expected)
        expect(item.signal_trials).toEqual(direct.signal_trials)
      }
    }
  })

  it('never transfers a rendering’s digital silence to another rendering', () => {
    const replay = { primary_peak: 0, probe_peak: 0, primary_ms: 80, probe_ms: 80 }
    const levels = { samples: 32000, peak_abs: 0, rms_floor: 0, bias_abs: 0, zeros: 32000,
      zero_run: 32000, repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
    for (const slot of slots) {
      const silent = { ...direct.signal_trials[slot], levels, replay }
      const item = row({ ...direct, signal_trials: { ...direct.signal_trials, [slot]: silent } })
      expect(item.signal_trials?.[slot]).toEqual(silent)
      expect(slots.map(key => simulatedOutcome(item, key)))
        .toEqual(slots.map((key, i) => key === slot ? null : outcomes[i]))

      // A single nonzero sample can still round down to zero RMS. No
      // detector, activity threshold or gain policy is inferred here.
      const quiet = { ...silent, levels: { ...levels, peak_abs: 1, zeros: 31999, zero_run: 31999 },
        trial_voice: { frames: 25, voiced: 0, strong: 0, longest: 0 } }
      const present = row({ ...direct, signal_trials: { ...direct.signal_trials, [slot]: quiet } })
      expect(slots.map(key => simulatedOutcome(present, key))).toEqual(outcomes)
    }
  })

  it('uses the selected trial alone even if another text is identical or a detector crosses', () => {
    const peaks = { primary_peak: 1, probe_peak: 1, primary_ms: 80, probe_ms: 80 }
    const missing = { status: 'unavailable', text: null, guess: null }
    for (const trial of [
      { ...missing, status: 'pending' }, missing, { ...missing, failure: 'empty', replay: peaks },
      { ...missing, failure: 'quality', quality: 1, replay: peaks },
      { ...local, guess: { ...local.guess, target: null }, replay: peaks },
      { ...local, guess: { ...local.guess, target: 'other' } },
      { ...local, guess: { ...local.guess, named: false } },
      done('Nexa, ¿cómo está la luz?', 'light_state', null),
      done('Nexa, ¿cómo está el aire?', 'climate_state', 'other'),
      done('Nexa, activá una escena', 'scene', null),
      done('Nexa, apagá la luz y prendé el aire', 'compound', null),
    ]) {
      const item = inspect(trial)
      expect(simulatedOutcome(item, 'other_neutral')).toBeNull()
      expect(simulatedOutcome(item, 'hp100')).toBe(outcomes[3])
    }
    const quiet = { ...peaks, primary_peak: 0, probe_peak: 0 }
    expect(simulatedOutcome(inspect({ ...deskOff, replay: quiet }), 'other_neutral')).toBe(outcomes[1])
  })

  it('requires its own literal initial name and vetoes conflicting proposals without inventing a new one', () => {
    for (const text of ['Apagá el escritorio', 'Dijo Nexa, apagá el escritorio', 'Néxa, apagá el escritorio',
      'Nexa, Nexa, apagá el escritorio', 'Nexa, no apagues el escritorio', 'Nexa, jamás apagues el escritorio',
      'Nexa, prendé y apagá el escritorio', 'Nexa, prendé el escritorio']) {
      expect(simulatedOutcome(inspect({ ...deskOff, text }), 'other_neutral')).toBeNull()
    }
    expect(simulatedOutcome(inspect({ ...deskOn, text: deskOff.text }), 'other_neutral')).toBeNull()
    expect(simulatedOutcome(inspect(blocked), 'other_neutral')).toContain('Sin cambios')
    vi.stubGlobal('Intl', { Segmenter: undefined })
    const item = inspect(deskOff)
    expect(simulatedOutcome(item, 'other_neutral')).toBeNull()
    expect(simulatedOutcome(item, 'first')).toBe(outcomes[3])
  })

  it('supports only the known fictional effects, queries and explicit no-change outcomes', () => {
    for (const [trial, result] of [
      [done('Nexa, poné la luz amarilla', 'yellow', 'living'), '#FFFF00'],
      [done('Nexa, poné la luz al 40 por ciento', 'brightness', 'living', 40), '40 % de brillo'],
      [done('Nexa, ¿qué hora es?', 'time', null), 'Consulta sin cambios'],
      [done('Nexa, ¿cómo está la luz del escritorio?', 'light_state', 'escritorio'), 'Consulta sin cambios'],
      [done('Nexa, prendé el aire', 'clarify', null), 'aclaración'],
    ] as const) expect(simulatedOutcome(inspect(trial), 'other_neutral')).toContain(result)
    expect(simulatedOutcome(inspect(done('Nexa, prendé el living', 'room_on', 'living')), 'other_neutral')).toBeNull()
  })

  it.each([
    done('Nexa, apagá la luz', 'yellow', 'living'),
    done('Nexa, apagá la luz', 'brightness', 'living', 40),
    done('Nexa, apagá la luz', 'light_on', 'living'),
    done('Nexa, encendé las luces', 'brightness', 'living', 0),
    done('Nexa, prendé la luz', 'yellow', 'living'),
    done('Nexa, apagá la luz del escritorio', 'room_off', 'escritorio'),
    done('Nexa, prendé las luces del escritorio', 'room_on', 'escritorio'),
    done('Nexa, apagá la luz del escritorio', 'light_off', 'hall'),
    done('Nexa, apagá la luz del living y del hall', 'light_off', 'hall'),
    done('Nexa, poné la luz de la cocina amarilla', 'yellow', 'living'),
    done('Nexa, ¿qué significa apagar la luz?', 'light_off', 'living'),
    done('Nexa, ¿podés explicarme cómo apagar la luz?', 'light_off', 'living'),
    done('Nexa, apagá la luz?!.', 'light_off', 'living'),
    done('Nexa, «apagá la luz»', 'light_off', 'living'),
  ])('abstains on a contradiction in any signal slot without rewriting the reading (%#)', trial => {
    for (const slot of slots) {
      const item = row({ ...direct, signal_trials: { ...direct.signal_trials, [slot]: trial } })
      expect(simulatedOutcome(item, slot)).toBeNull()
      expect(item.signal_trials?.[slot]).toEqual(trial)
      expect(simulatedOutcome(item, 'first')).toBe(outcomes[3])
    }
  })

  it('keeps questions and clarification distinct from effects and preserves polite requests and settings', () => {
    for (const [trial, result] of [
      [done('Nexa, ¿cómo se apaga la luz?', 'clarify', null), 'aclaración'],
      [done('Nexa, ¿cómo está la luz?', 'light_state', 'living'), 'Consulta sin cambios'],
      [done('Nexa, ¿podés apagar la luz?!', 'light_off', 'living'), 'Se apagaría la luz del living.'],
      [done('Nexa? Apagá la luz!', 'light_off', 'living'), 'Se apagaría la luz del living.'],
      [done('Nexa, ¿podrías poner la luz amarilla?', 'yellow', 'living'), '#FFFF00'],
      [done('Nexa, poné amarillas las luces del escritorio', 'yellow', 'escritorio'), 'Cosmos seguiría igual'],
      [done('Nexa, subí el brillo al cuarenta por ciento', 'brightness', 'hall', 40), '40 % de brillo'],
      [done('Nexa, encendé la luz al 40 %', 'light_on', 'living'), outcomes[3]],
    ] as const) expect(simulatedOutcome(inspect(trial), 'other_neutral')).toContain(result)
  })

  it.each([
    'Nexa', 'Nexa?', '¿Nexa?', '¿Nexa? …', 'Nexa, ¿podés?', 'Nexa, podés', 'Nexa, ¿podrías, por favor?',
    'Nexa ¿podés? ¿Apagamos la luz?', 'Nexa ¿podés? Apagá la luz.', 'Nexa, ¿podés ¿apagar la luz?',
    '¿Nexa? ¿Apagá la luz?', '¿Nexa, apagá la luz?', 'Nexa, ¿podés decirme cuáles luces apagar?',
    'Nexa, ¿podés decirme cuánta luz apagar?', 'Nexa, ¿podés decirme cuántas luces apagar?',
    'Nexa, ¿podés decirme quiénes van a apagar la luz?', 'Nexa, podés decirme cuáles luces apagar',
    'Nexa, cuántas luces apagar', 'Nexa, que nadie apague la luz',
    'Nexa, quiero que nadie apague la luz', 'Nexa, por nada del mundo apagá la luz',
    'Nexa, ¿podés no apagar la luz?', 'Nexa, ¿podés repetir «apagá la luz»?',
    '¿Nexa? Jamás apagues las luces.', '¿Nexa? “Apagá la luz”', 'Nexa, prended la luz.',
    'Nexa, encended las luces.', 'Nexa, apagad y prended la luz.',
    'Nexa, pagá la luz', 'Nexa, pagad la luz', 'Nexa, ¿podés pagar la luz?',
    'Nexa, ¿podré apagar la luz?', 'Nexa, ¿podría apagar la luz?', 'Nexa, puedo apagar la luz',
    'Nexa, buenos días, podré apagar la luz.', 'Nexa… podria apagar la luz', 'Nexa, podre apagar la luz',
  ])('a name or a polite opening alone cannot support a switch (%#)', text => {
    expect(simulatedOutcome(inspect(done(text, 'light_off', 'living')), 'other_neutral')).toBeNull()
  })

  it('separates a question on the name from the actual body without deriving an effect', () => {
    for (const [trial, result] of [
      [done('¿Nexa? Apagá la luz', 'light_off', 'living'), 'Se apagaría la luz del living.'],
      [done('¿NEXA? ¿Podés prender la luz?!', 'light_on', 'living'), outcomes[3]],
      [done('¿Nexa? Poné la luz amarilla', 'yellow', 'living'), '#FFFF00'],
      [done('¿Nexa? La luz al 40 %', 'brightness', 'living', 40), '40 % de brillo'],
      [done('Nexa, apagad las luces.', 'light_off', 'living'), 'Se apagaría la luz del living.'],
      [done('Nexa, encended las luces.', 'light_on', 'living'), outcomes[3]],
      [done('Nexa, ¿podés poner la luz al 40 %?', 'brightness', 'living', 40), '40 % de brillo'],
      [done('Nexa, ¿podés apagar la luz?', 'clarify', null), 'aclaración'],
      [done('Nexa, apagad la luz.', 'blocked', null), 'Sin cambios'],
    ] as const) expect(simulatedOutcome(inspect(trial), 'other_neutral')).toContain(result)
    for (const trial of [
      done('Nexa, apagad la luz.', 'light_on', 'living'),
      done('Nexa, apagad la luz.', 'unknown', null),
      done('Nexa, apagad la luz.', 'brightness', 'living', 40),
      done('Nexa, encended las luces.', 'yellow', 'living'),
      done('Nexa, prended las luces.', 'light_on', null),
      done('¿Nexa? Apagá la luz', 'unknown', 'living'),
      done('Nexa?', 'yellow', 'living'), done('Nexa, ¿podés?', 'brightness', 'living', 40),
    ]) expect(simulatedOutcome(inspect(trial), 'other_neutral')).toBeNull()
  })

  it('keeps all three principal projections independent of the additional signal veto', () => {
    const text = 'Nexa, apagá la luz'
    const yellow = done(text, 'yellow', 'living')
    const light = done(text, 'brightness', 'living', 40)
    const item = row({ ...direct, text, alternative: text, check: 'done',
      evaluation: { ...direct.evaluation, text, status: 'done', first: yellow.guess,
        second: light.guess, third: local.guess },
      signal_trials: { neutral: yellow, peak: light, hp100: { ...local, text } },
    })
    expect(simulatedOutcome(item, 'first')).toContain('#FFFF00')
    expect(simulatedOutcome(item, 'second')).toContain('40 % de brillo')
    expect(simulatedOutcome(item, 'third')).toBe(outcomes[3])
    for (const slot of slots) expect(simulatedOutcome(item, slot)).toBeNull()
  })

  it('keeps conflicting questions out of legacy regular expression state', () => {
    const text = 'Nexa, ¿podés explicarme cómo apagar la luz de CentinelaSintética?'
    const item = inspect(done(text, 'light_off', 'living'))
    const previous = Reflect.get(RegExp, 'input')
    try {
      // Seed after validation. Even an assertion can run another regex.
      Reflect.set(RegExp, 'input', 'synthetic-baseline')
      const result = simulatedOutcome(item, 'other_neutral')
      const after = Reflect.get(RegExp, 'input')
      expect(after).toBe('synthetic-baseline')
      expect(result).toBeNull()
    } finally {
      Reflect.set(RegExp, 'input', previous)
    }
  })

  it('refuses missing channels, absent slots and every non-direct origin', () => {
    const { channels: __, ...legacy } = direct
    const { origin: ___, ...old } = direct.evaluation
    const withOrigin = (origin: string) => ({ ...direct, signal_trials: active, evaluation: { ...direct.evaluation, origin } })
    for (const item of [
      { ...legacy, signal_trials: active }, { ...direct, signal_trials: active, evaluation: old },
      withOrigin('secondary'), withOrigin('cut'),
      { ...direct, evaluation: { ...direct.evaluation, origin: 'ambiguous' } },
      { ...withOrigin('follow_up'), kind: 'follow_up' },
      { ...withOrigin('recovered'), kind: 'recovered' },
      { ...withOrigin('ambient'), kind: 'conversation', session: 1, admitted: null },
      { ...incomplete, room_id: 'living' },
    ]) {
      const rejected = row(item)
      for (const key of slots) expect(simulatedOutcome(rejected, key)).toBeNull()
    }
    const item = row({ ...direct, signal_trials: active })
    expect(simulatedOutcome(item, 'other_neutral')).toBeNull()
    expect(simulatedOutcome(item, 'neutral')).toBe(outcomes[0])
  })
})

async function toggle(detail: HTMLDetailsElement) {
  const changed = new Promise(resolve => detail.addEventListener('toggle', resolve, { once: true }))
  detail.querySelector('summary')!.click()
  await changed
  await tick()
}

it('shows each conditional effect only in its expanded slot and retires it with the page', async () => {
  const source = writable(page(direct))
  const current = fromStore(source)
  const target = document.createElement('div')
  document.body.append(target)
  const load = vi.fn()
  const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
  const writes = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
  const view = mount(PrivateTranscripts, { target, props: { get page() { return current.current }, busy: false, load, close() {} } })
  const panel = () => target.querySelector<HTMLDetailsElement>('article .signal-trials')!
  const results = () => [...panel().querySelectorAll('dd')].map(dd => dd.querySelector('.outcome')?.textContent)
  try {
    const initial = panel()
    expect(initial.open).toBe(false)
    expect(initial.querySelector('.outcome')).toBeNull()
    await toggle(initial)
    expect(results()).toEqual(outcomes.map(effect => 'Casa ficticia' + effect))
    expect(initial.querySelector('button, a, form, input, audio, video')).toBeNull()
    expect(target.textContent).toContain('las tres lecturas principales por separado')
    expect(initial.textContent).toContain('se comprueban además los datos del canal')
    expect(initial.textContent).toContain('que el texto contradice el efecto')
    expect(target.textContent).toContain('no predice la admisión')
    expect(target.textContent).toContain('no verifica permisos')
    await toggle(initial)
    expect(initial.querySelector('.outcome')).toBeNull()
    await toggle(initial)

    // Same room, index and revision. Repeated text still needs its own interpretation.
    source.set(page({ ...direct, signal_trials: {
      neutral: local, other_neutral: { ...local, guess: { ...local.guess, target: null } },
      peak: blocked, hp100: sample.signal_trials.hp100,
    } }))
    await tick()
    expect(initial.isConnected).toBe(false)
    expect(panel().open).toBe(false)
    expect(panel().querySelector('.outcome')).toBeNull()
    await toggle(panel())
    const readings = [...panel().querySelectorAll('dd')]
    expect(readings[1]?.textContent).toContain('Mismo texto que el canal activo')
    expect(readings[1]?.textContent).toContain('Sin simulación para esta lectura')
    expect(readings[2]?.textContent).toContain('Pedido bloqueado')
    expect(readings[3]?.textContent).toBe('Sin resultado')
    expect(results()).toEqual(['Casa ficticia' + outcomes[3], undefined, expect.stringContaining('Sin cambios'), undefined])

    const contrary = done('Nexa, apagá la luz', 'brightness', 'living', 40)
    source.set(page({ ...direct, signal_trials: { ...direct.signal_trials, peak: contrary } }))
    await tick()
    await toggle(panel())
    const contradicted = panel().querySelectorAll('dd')[2]!
    expect(contradicted.textContent).toContain(contrary.text)
    expect(contradicted.textContent).toContain('Ajustar brillo al 40 %')
    expect(contradicted.textContent).toContain('Sin simulación para esta lectura')
    expect(contradicted.textContent).not.toContain('Se ajustaría')
    expect(results()).toEqual(outcomes.map((effect, i) => i === 2 ? undefined : 'Casa ficticia' + effect))

    source.set(page({ ...direct, channels: card(25, 0, 0) }))
    await tick()
    await toggle(panel())
    const silent = panel().querySelector('dd')!
    expect(silent.textContent).toContain(deskOn.text)
    expect(silent.textContent).toContain('Encender sala · Escritorio')
    expect(silent.textContent).toContain('Sin simulación')
    expect(results()).toEqual([undefined, 'Casa ficticia' + outcomes[1], undefined, undefined])

    source.set(page({ ...direct, evaluation: { ...direct.evaluation, origin: 'ambiguous' } }))
    await tick()
    await toggle(panel())
    expect(target.querySelector('article .outcome')).toBeNull()
    expect(target.querySelector('article header')?.textContent).toContain('Sin simulación')
    expect(request).not.toHaveBeenCalled()
    expect(writes).not.toHaveBeenCalled()
    expect(load).not.toHaveBeenCalled()
  } finally {
    await unmount(view)
    expect(target.textContent).toBe('')
    target.remove()
  }
})
