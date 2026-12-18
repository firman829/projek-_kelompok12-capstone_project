import Constants from 'expo-constants';
import { Platform } from 'react-native';

export type ChatHistoryItem = {
  role: 'user' | 'assistant';
  content: string;
};

export type SourceCitation = {
  document_id: string;
  filename: string;
  page: number;
  snippet: string;
  score: number;
  distance: number;
  has_ocr: boolean;
  table_count: number;
  snapshot_url?: string | null;
  kind: string;
};

export type PlantIdentification = {
  nama_umum: string;
  nama_latin: string;
  famili: string;
  ciri_daun: string;
  khasiat_utama: string;
  cara_pengolahan: string;
  perhatian: string;
  keyakinan: 'tinggi' | 'sedang' | 'rendah' | 'tidak_diketahui';
};

export type AskResponse = {
  answer: string;
  mode: 'qa' | 'identify_and_qa';
  model: string;
  rag_used: boolean;
  identification?: PlantIdentification | null;
  visual_observation?: string | null;
  sources: SourceCitation[];
  warning?: string | null;
};

export type HealthResponse = {
  status: 'ok' | 'degraded';
  service: string;
  ollama_connected: boolean;
  ollama_url: string;
  ollama_model: string;
  resolved_model?: string | null;
  model_available: boolean;
  available_models: string[];
  chroma_connected: boolean;
  chroma_path: string;
  stored_pages: number;
  stored_documents: number;
  message: string;
};

export function resolveDefaultApiUrl(): string {
  const configured = process.env.EXPO_PUBLIC_API_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, '');
  }

  if (Platform.OS === 'web') {
    if (typeof window !== 'undefined' && window.location?.hostname) {
      return `http://${window.location.hostname}:8001`;
    }
    return 'http://127.0.0.1:8001';
  }

  const hostUri = Constants.expoConfig?.hostUri;
  if (hostUri) {
    const host = hostUri.split(':')[0];
    if (host) {
      return `http://${host}:8001`;
    }
  }

  return Platform.OS === 'android'
    ? 'http://10.0.2.2:8001'
    : 'http://127.0.0.1:8001';
}

export async function fetchBackendHealth(
  baseUrl: string = resolveDefaultApiUrl(),
): Promise<HealthResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const response = await fetch(`${cleanUrl}/api/health`);
  if (!response.ok) {
    throw new Error(`Backend merespons status ${response.status}.`);
  }
  return (await response.json()) as HealthResponse;
}

export async function askPlantAssistant({
  question,
  imageUri,
  history = [],
  baseUrl = resolveDefaultApiUrl(),
}: {
  question: string;
  imageUri?: string;
  history?: ChatHistoryItem[];
  baseUrl?: string;
}): Promise<AskResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const formData = new FormData();
  formData.append('question', question);
  formData.append('history', JSON.stringify(history.slice(-6)));

  if (imageUri) {
    if (Platform.OS === 'web') {
      const fileResponse = await fetch(imageUri);
      const blob = await fileResponse.blob();
      formData.append('image', blob, 'leaf.jpg');
    } else {
      const extension = imageUri.split('.').pop()?.toLowerCase();
      const mimeType =
        extension === 'png'
          ? 'image/png'
          : extension === 'webp'
            ? 'image/webp'
            : 'image/jpeg';
      const nativeFile = {
        uri: imageUri,
        name: `leaf.${extension === 'png' || extension === 'webp' ? extension : 'jpg'}`,
        type: mimeType,
      };
      formData.append('image', nativeFile as unknown as Blob);
    }
  }

  const response = await fetch(`${cleanUrl}/api/ask`, {
    method: 'POST',
    body: formData,
  });

  const payload = (await response.json().catch(() => null)) as
    | (AskResponse & { detail?: string })
    | null;

  if (!response.ok) {
    throw new Error(
      payload?.detail ||
        `Permintaan ke server gagal dengan status ${response.status}.`,
    );
  }

  if (!payload) {
    throw new Error('Respons server kosong atau tidak valid.');
  }

  return payload;
}
