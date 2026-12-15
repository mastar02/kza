import { record } from './session'

const labels = {
  conversation: 'Charla', command: 'Pedido', follow_up: 'Seguimiento', recovered: 'Pedido recuperado',
}

export type PrivateRow = {
  index: number; at: number; kind: keyof typeof labels; session: number | null; voice: number | null
  text: string | null; alternative: string | null; changed: boolean; check: 'pending' | 'done' | 'unavailable'
  admitted: boolean | null; continues: boolean; interrupted: boolean; duration: number
}

export type PrivatePage = {
  private: true; room: string; revision: string; rows: PrivateRow[]; older: number
}

const positive = (n: unknown): n is number => typeof n === 'number' && Number.isSafeInteger(n) && n > 0
const content = (s: unknown): s is string | null =>
  s === null || (typeof s === 'string' && s.trim().length > 0 && s.length <= 4096)

export function privatePage(items: readonly unknown[], room: string, revision: string, before: number): PrivatePage {
  if (!room || !revision || items.length > 24 || !Number.isSafeInteger(before) || before < 0) throw new Error('Invalid page')
  let cursor = before || Number.MAX_SAFE_INTEGER
  let older = 0
  const rows = items.map((item, i): PrivateRow => {
    const row = record(item)
    if (!row || row.room_id !== room || !positive(row.index) || row.index >= cursor ||
        !positive(row.at_ms) || !positive(row.duration_ms) || row.duration_ms > 12000 ||
        !positive(row.expires_at) || row.expires_at > Math.floor(row.at_ms / 1000) + 86400 ||
        typeof row.kind !== 'string' || !Object.hasOwn(labels, row.kind) ||
        (row.session !== null && (!positive(row.session) || row.session > row.index)) ||
        (row.voice !== null && (!positive(row.voice) || row.voice > 8)) ||
        typeof row.older !== 'boolean' || (row.older && i !== 23) ||
        !content(row.text) || !content(row.alternative) ||
        (row.check !== 'done' && row.check !== 'pending' && row.check !== 'unavailable') ||
        (row.check === 'done') !== (row.alternative !== null) ||
        typeof row.changed !== 'boolean' || (row.changed && (!row.text || !row.alternative)) ||
        typeof row.continues !== 'boolean' || typeof row.interrupted !== 'boolean' ||
        (row.admitted !== null && typeof row.admitted !== 'boolean') ||
        (row.kind === 'conversation'
          ? !row.session || !row.text || row.admitted !== null
          : row.session !== null || row.voice !== null || row.continues || row.interrupted)) {
      throw new Error('Invalid private transcript')
    }
    cursor = row.index
    if (row.older) older = cursor
    return {
      index: cursor, at: row.at_ms, duration: row.duration_ms, kind: row.kind as keyof typeof labels,
      session: row.session, voice: row.voice, text: row.text, alternative: row.alternative,
      check: row.check, changed: row.changed, admitted: row.admitted,
      continues: row.continues, interrupted: row.interrupted,
    }
  })
  rows.sort((a, b) => a.at - b.at || a.index - b.index)
  return { private: true, room, revision, rows, older }
}

export function voiceLabel(row: PrivateRow): string {
  if (row.kind !== 'conversation') return labels[row.kind]
  return row.voice === null ? 'Voz sin asignar' : 'Voz ' + row.voice
}
