import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { PHRASE_KEY, readPhrases, parsePhrases } from '@/lib/transcript-review';
import type { RawModelInfo } from '@/hooks/useTranscriptionModels';
import { Button } from './ui/button';

interface Props {
  selectedModel?: string;
  onSelect: (name: string) => void;
}

async function readModel() {
  const models = await invoke<RawModelInfo[]>('qwen_get_available_models');
  return models[0] ?? null;
}

export function QwenModelManager({ selectedModel, onSelect }: Props) {
  const [model, setModel] = useState<RawModelInfo | null>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [phrases, setPhrases] = useState('');
  const [saved, setSaved] = useState(phrases);

  useEffect(() => {
    const initial = readPhrases();
    setPhrases(initial);
    setSaved(initial);
    let disposed = false;
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const info = await readModel();
        if (disposed) return;
        setModel(info);
        if (info && typeof info.status === 'object' && 'Downloading' in info.status) {
          timer = setTimeout(refresh, 2000);
        }
      } catch (err) {
        if (!disposed) setError(String(err));
      }
    };
    void refresh();
    return () => { disposed = true; clearTimeout(timer); };
  }, []);

  const ready = model?.status === 'Available';
  const installing = (!ready && busy) || (model && typeof model.status === 'object' && 'Downloading' in model.status);
  const selected = ready && selectedModel === model.name;

  const handleClick = async () => {
    if (!model) return;
    setBusy(true);
    setError('');
    try {
      if (!ready) {
        await invoke('qwen_install');
        setModel(await readModel());
        return;
      }
      await invoke('api_save_transcript_config', {
        provider: 'qwen3Asr', model: model.name, apiKey: null,
      });
      onSelect(model.name);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-lg border bg-white p-4 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-semibold">Qwen3-ASR 1.7B · MLX</h3>
        {installing ? (
          <Button variant="outline" onClick={() => {
            void invoke('qwen_cancel_install').catch(err => setError(String(err)));
          }}>Cancel setup</Button>
        ) : model && (
          <Button onClick={handleClick} disabled={busy || selected}>
            {selected ? 'Selected' : ready ? 'Use model' : 'Set up locally'}
          </Button>
        )}
      </div>
      <p className="text-sm text-gray-600">
        {model === null ? 'Requires macOS on Apple Silicon.' :
          'Live transcripts label microphone and system audio separately. One local model unloads when the recording or file finishes.'}
      </p>
      {model && !ready && (
        <p className="text-xs text-gray-600" role="status">
          {installing ? 'Preparing the MLX runtime and verifying model files. This may take several minutes.' :
            'Requires uv. Setup installs an isolated Python runtime and downloads about 1.31 GB of model files from Hugging Face. Audio stays on this Mac.'}
        </p>
      )}
      {ready && (
        <details className="text-xs text-gray-600">
          <summary className="cursor-pointer font-medium">Transcript corrections · 术语校正</summary>
          <p className="my-2">Use a specific phrase of at least 3 characters on the left. One rule per line, up to 40.
            Applies locally to labelled transcripts, copies and new summaries. Original words are preserved.</p>
          <textarea className="w-full rounded-md border p-2 text-sm" rows={3} maxLength={5000}
            aria-label="Transcript correction phrases" placeholder="上报时间类型 => 上报事件类型"
            value={phrases} onChange={event => setPhrases(event.currentTarget.value)} />
          <Button variant="outline" size="sm" disabled={saved === phrases} onClick={() => {
            const count = phrases.split('\n').filter(line => line.trim()).length;
            if (parsePhrases(phrases).length !== count) {
              setError('Check for repeated phrases or invalid rules. Use 3–60 characters => 1–60 characters.');
              return;
            }
            try {
              localStorage.setItem(PHRASE_KEY, phrases);
              setSaved(phrases);
              setError('');
            } catch { setError('Could not save local corrections.'); }
          }}>{saved === phrases ? 'Saved' : 'Save phrases'}</Button>
        </details>
      )}
      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
    </div>
  );
}
