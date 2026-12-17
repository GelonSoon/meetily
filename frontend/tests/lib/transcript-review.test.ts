import { describe, expect, test } from 'bun:test';
import { audioSource, formatTurn, parsePhrases, reviewText } from '../../src/lib/transcript-review';

describe('live source attribution and terminology', () => {
  test('keeps historical, mixed and imported transcripts unchanged', () => {
    expect(audioSource('Audio')).toBeUndefined();
    expect(formatTurn({ text: '这起时间' })).toBe('这起时间');
    expect(formatTurn({ text: 'Hello', speaker: null })).toBe('Hello');
  });

  test('labels the source rather than guessing a participant', () => {
    expect(formatTurn({ speaker: 'mic', text: '收到。' })).toBe('[麦克风] 收到。');
    expect(formatTurn({ speaker: 'system', text: 'Confirmed.' })).toBe('[System audio] Confirmed.');
  });

  test('uses local context and preserves the raw ASR words', () => {
    const turn = { speaker: 'system', text: '这起时间的发生时间是下午，处理时间为半小时。' } as const;
    expect(formatTurn(turn)).toBe('[系统音频] 这起事件的发生时间是下午，处理时间为半小时。');
    expect(turn.text).toContain('这起时间');
    expect(reviewText({ speaker: 'mic', text: '时间总线和时间监听器，时间戳和截止时间。' }))
      .toBe('事件总线和事件监听器，时间戳和截止时间。');
  });

  test('matches custom phrases literally, longest first, without cascading', () => {
    const rules = '时间 => 事件\n上报时间 => 上报事件\n上报时间类型 => 上报事件类别\n上报事件类别 => 循环\nAPI.v2 => API.v3';
    expect(parsePhrases(rules)).toHaveLength(4);
    expect(reviewText({ speaker: 'mic', text: '上报时间类型和时间，API.v2 APIxv2' }, rules))
      .toBe('上报事件类别和时间，API.v3 APIxv2');
    expect(reviewText({ text: '上报时间类型' }, rules)).toBe('上报时间类型');
  });
});
