import React from 'react';
import { afterAll, expect, mock, test } from 'bun:test';
import { act, create } from 'react-test-renderer';
import { qwenLanguage, QWEN_LANGUAGES } from '../../src/constants/languages';

const original = { ...await import('@tauri-apps/api/core') };
const model = 'qwen3-asr-1.7b-4bit';
let available = true;
const invoke = mock(async (command: string) => {
  if (command === 'qwen_get_available_models') {
    return [{ name: model, status: available ? 'Available' : 'Missing', size_mb: 1254 }];
  }
  if (command === 'whisper_get_available_models') {
    return [{ name: 'medium', status: 'Available', size_mb: 514 }];
  }
  return [];
});
mock.module('@tauri-apps/api/core', () => ({ invoke }));
afterAll(() => mock.module('@tauri-apps/api/core', () => original));

const { useTranscriptionModels } = await import('../../src/hooks/useTranscriptionModels');

test('batch and retranscription use the saved Qwen model, without substituting Whisper', async () => {
  let state!: ReturnType<typeof useTranscriptionModels>;
  function Probe() {
    state = useTranscriptionModels({ provider: 'qwen3Asr', model });
    return null;
  }
  const tree = create(<Probe />);
  await act(async () => { await state.fetchModels(); });
  expect(state.selectedModelKey).toBe('qwen3Asr:' + model);
  expect(state.availableModels.map(m => m.provider)).toEqual(['whisper', 'qwen3Asr']);
  available = false;
  await act(async () => { await state.fetchModels(); });
  expect(state.selectedModelKey).toBe('');
  await act(async () => { state.setSelectedModelKey('whisper:medium'); });
  available = true;
  await act(async () => { await state.fetchModels(); });
  expect(state.selectedModelKey).toBe('whisper:medium');
  tree.unmount();
});

test('Qwen supports Mandarin and Cantonese, and does not request Whisper translation', () => {
  expect(qwenLanguage('zh')).toBe('zh');
  expect(qwenLanguage('yue')).toBe('yue');
  expect(qwenLanguage('auto-translate')).toBe('auto');
  expect(qwenLanguage('unsupported')).toBe('auto');
  expect(new Set(QWEN_LANGUAGES.map(language => language.code)).size).toBe(31);
});
