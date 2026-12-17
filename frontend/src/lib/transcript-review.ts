import type { Transcript } from '@/types';

export type AudioSource = 'mic' | 'system';
type Turn = Pick<Transcript, 'text' | 'speaker'>;

export function audioSource(value: unknown): AudioSource | undefined {
  return value === 'mic' || value === 'system' ? value : undefined;
}

export function sourceLabel(turn: Turn): string {
  const chinese = /[\u3400-\u9fff]/u.test(turn.text);
  switch (turn.speaker) {
    case 'mic': return chinese ? '麦克风' : 'Mic';
    case 'system': return chinese ? '系统音频' : 'System audio';
    default: return '';
  }
}

export const PHRASE_KEY = 'qwen.transcriptPhrases.v1';

export function readPhrases(): string {
  try { return localStorage.getItem(PHRASE_KEY) ?? ''; }
  catch { return ''; }
}

// Match literal phrases once, longest first. A bare homophone is too ambiguous.
export function parsePhrases(input: string): [string, string][] {
  const rules = new Map<string, string>();
  for (const line of input.split('\n').slice(0, 40)) {
    const [from, to, extra] = line.split('=>').map(part => part.trim());
    if (extra === undefined && from.length >= 3 && from.length <= 60 &&
        to && to.length <= 60 && from !== to) rules.set(from, to);
  }
  return [...rules].sort(([a], [b]) => b.length - a.length);
}

// This is a presentation layer. SQLite, recovery data and transcripts.json
// keep the original ASR output. Never apply a global 时间 -> 事件 replacement.
export function reviewText(turn: Turn, phrases?: string): string {
  if (!audioSource(turn.speaker)) return turn.text;
  const rules = parsePhrases(phrases ?? readPhrases());
  // Prefer explicit event classifiers and unambiguous technical compounds.
  // Leave timing expressions such as 事件发生时间 and 处理时间 alone.
  const text = turn.text
    .replace(/((?:这|那|每|[一二两三四五六七八九十\d]+)起(?:安全|突发|异常|风险)?)时间(?!段|点|戳|表|轴|间隔)/gu, '$1事件')
    .replace(/时间(驱动架构|总线|监听器|订阅者|发布者|分发器|冒泡|溯源模式)/gu, '事件$1');
  if (!rules.length) return text;
  const pattern = rules.map(([from]) => from.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
  const replacements = new Map(rules);
  return text.replace(new RegExp(pattern, 'gu'), match => replacements.get(match)!);
}

export function formatTurn(turn: Turn): string {
  const label = sourceLabel(turn);
  return label ? '[' + label + '] ' + reviewText(turn) : turn.text;
}
