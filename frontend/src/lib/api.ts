import type { TaskState } from './task-state';

export interface ApiConfig {
  baseUrl: string;
  conversationId: string;
  /** Development-only header. Production authentication uses the HttpOnly session cookie. */
  developmentSessionId?: string;
  /** @deprecated Use developmentSessionId only for local backend development. */
  sessionId?: string;
}

export interface AssetReference {
  asset_id: string;
  role: 'image' | 'image_t1' | 'image_t2';
  /** Original selected filename, returned with persisted task/message assets when available. */
  original_filename?: string;
}

export interface CreateTaskInput {
  content: string;
  assets: AssetReference[];
  clientRequestId: string;
  responseLanguage?: 'auto' | 'zh' | 'en';
}

export interface TaskAccepted {
  task_id: string;
  state: TaskState;
  snapshot_url: string;
  events_url: string;
  cancel_url?: string;
  submitted_at?: string;
}

export interface TaskSnapshot {
  task_id: string;
  conversation_id: string;
  content: string;
  assets: AssetReference[];
  state: TaskState;
  stage: string;
  cancel_requested: boolean;
  created_at: string;
  updated_at: string;
  result: Record<string, unknown> | null;
  source: string;
  requested_module: string | null;
  parameters: Record<string, unknown>;
  retry_of_task_id: string | null;
  retry_mode: string;
  plan: Array<Record<string, unknown>>;
}

export interface TaskEvent {
  schema_version?: number;
  event_id?: number;
  task_id?: string;
  type: string;
  timestamp?: string;
  [key: string]: unknown;
}

export interface TaskListResponse {
  items: TaskSnapshot[];
}

export interface ApiSession {
  session_id: string;
  locale: string;
  created_at: string;
  expires_at: string;
}

export interface ApiConversation {
  conversation_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ApiConversation[];
  next_cursor?: string | null;
  has_more?: boolean;
}

export interface ApiMessage {
  message_id: string;
  role: 'user' | 'assistant';
  content: string;
  assets: AssetReference[];
  task_id?: string | null;
  created_at: string;
}

export interface MessageListResponse {
  items: ApiMessage[];
  next_cursor?: string | null;
  has_more?: boolean;
}

export interface ApiAsset {
  asset_id: string;
  status?: string;
  original_filename?: string;
  media_type?: string;
  size_bytes?: number;
  sha256?: string;
  width?: number;
  height?: number;
  bands?: number;
  preview_url: string;
  created_at?: string;
}

export interface ModuleCapability {
  name: string;
  display_name?: string;
  description?: string;
  enabled: boolean;
  runtime_state?: string;
  required_asset_roles?: string[];
  required_parameters?: string[];
  optional_parameters?: Record<string, Record<string, unknown>>;
  result_artifact_kinds?: string[];
  input_schema_version?: string;
  output_schema_version?: string;
}

export interface ModuleCatalogResponse {
  items: ModuleCapability[];
}

export interface ServiceReadiness {
  status: 'ready' | 'not_ready';
  checks: Record<string, string>;
}

export interface DirectModuleInput {
  clientRequestId: string;
  conversationId?: string;
  content?: string;
  assets: AssetReference[];
  parameters: Record<string, unknown>;
}

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
    public readonly code?: string,
    public readonly details?: unknown,
    public readonly requestId?: string,
    public readonly retryable?: boolean,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

function endpoint(config: ApiConfig, path: string): string {
  return `${config.baseUrl.replace(/\/$/, '')}${path}`;
}

function headers(config: ApiConfig, includeJson = false): HeadersInit {
  return {
    ...(config.developmentSessionId ? { 'X-Session-ID': config.developmentSessionId } : {}),
    ...(includeJson ? { 'Content-Type': 'application/json' } : {}),
  };
}

async function parseResponse<T>(response: Response): Promise<T> {
  if (response.ok) return response.json() as Promise<T>;
  const data = await response.json().catch(() => null) as {
    error?: {
      code?: string;
      message?: string;
      details?: unknown;
      request_id?: string;
      retryable?: boolean;
    };
  } | null;
  const error = data?.error;
  throw new ApiError(
    response.status,
    error?.message ?? `请求失败（HTTP ${response.status}）`,
    error?.code,
    error?.details,
    error?.request_id,
    error?.retryable,
  );
}

export async function getServiceReadiness(config: ApiConfig): Promise<ServiceReadiness> {
  const response = await fetch(endpoint(config, '/api/v1/health/ready'), {
    headers: headers(config),
    credentials: 'include',
  });
  if (response.status === 503) return response.json() as Promise<ServiceReadiness>;
  return parseResponse<ServiceReadiness>(response);
}

export async function createSession(config: ApiConfig): Promise<ApiSession> {
  const response = await fetch(endpoint(config, '/api/v1/sessions'), {
    method: 'POST',
    headers: headers(config, true),
    credentials: 'include',
    body: JSON.stringify({ client_name: 'starvision-web', locale: 'zh-CN' }),
  });
  return parseResponse<ApiSession>(response);
}

export async function getCurrentSession(config: ApiConfig): Promise<ApiSession> {
  const response = await fetch(endpoint(config, '/api/v1/sessions/current'), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<ApiSession>(response);
}

export async function createConversation(config: ApiConfig, title: string): Promise<ApiConversation> {
  const response = await fetch(endpoint(config, '/api/v1/conversations'), {
    method: 'POST',
    headers: headers(config, true),
    credentials: 'include',
    body: JSON.stringify({ title }),
  });
  return parseResponse<ApiConversation>(response);
}

export async function listConversations(config: ApiConfig): Promise<ConversationListResponse> {
  const response = await fetch(endpoint(config, '/api/v1/conversations'), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<ConversationListResponse>(response);
}

export async function listMessages(
  config: ApiConfig,
  conversationId: string,
  limit = 20,
): Promise<MessageListResponse> {
  const response = await fetch(endpoint(
    config,
    `/api/v1/conversations/${encodeURIComponent(conversationId)}/messages?limit=${limit}`,
  ), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<MessageListResponse>(response);
}

export async function listModules(config: ApiConfig): Promise<ModuleCatalogResponse> {
  const response = await fetch(endpoint(config, '/api/v1/modules'), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<ModuleCatalogResponse>(response);
}

export async function uploadAsset(config: ApiConfig, file: File): Promise<ApiAsset> {
  const body = new FormData();
  body.set('file', file);
  body.set('purpose', 'inference');
  const response = await fetch(endpoint(config, '/api/v1/assets'), {
    method: 'POST',
    headers: headers(config),
    credentials: 'include',
    body,
  });
  return parseResponse<ApiAsset>(response);
}

export async function executeModule(
  config: ApiConfig,
  moduleName: string,
  input: DirectModuleInput,
): Promise<TaskAccepted> {
  const response = await fetch(endpoint(config, `/api/v1/modules/${encodeURIComponent(moduleName)}/executions`), {
    method: 'POST',
    headers: headers(config, true),
    credentials: 'include',
    body: JSON.stringify({
      client_request_id: input.clientRequestId,
      ...(input.conversationId === undefined ? {} : { conversation_id: input.conversationId }),
      ...(input.content === undefined ? {} : { content: input.content }),
      assets: input.assets,
      parameters: input.parameters,
    }),
  });
  return parseResponse<TaskAccepted>(response);
}

export async function createMessageTask(config: ApiConfig, input: CreateTaskInput): Promise<TaskAccepted> {
  const response = await fetch(endpoint(config, `/api/v1/conversations/${encodeURIComponent(config.conversationId)}/messages`), {
    method: 'POST',
    headers: headers(config, true),
    credentials: 'include',
    body: JSON.stringify({
      content: input.content,
      assets: input.assets,
      client_request_id: input.clientRequestId,
      response_language: input.responseLanguage ?? 'auto',
    }),
  });
  return parseResponse<TaskAccepted>(response);
}

/** @deprecated Use createMessageTask for natural-language task submission. */
export async function createTask(config: ApiConfig, input: CreateTaskInput): Promise<TaskAccepted> {
  return createMessageTask(config, input);
}

export async function getTask(config: ApiConfig, taskId: string): Promise<TaskSnapshot> {
  const response = await fetch(endpoint(config, `/api/v1/tasks/${encodeURIComponent(taskId)}`), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<TaskSnapshot>(response);
}

export async function listTasks(config: ApiConfig, limit = 20): Promise<TaskListResponse> {
  const response = await fetch(endpoint(config, `/api/v1/tasks?limit=${limit}`), {
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<TaskListResponse>(response);
}

export async function cancelTask(config: ApiConfig, taskId: string): Promise<TaskSnapshot> {
  const response = await fetch(endpoint(config, `/api/v1/tasks/${encodeURIComponent(taskId)}/cancel`), {
    method: 'POST',
    headers: headers(config),
    credentials: 'include',
  });
  return parseResponse<TaskSnapshot>(response);
}

export async function streamTaskEvents(
  config: ApiConfig,
  taskId: string,
  onEvent: (event: TaskEvent) => void,
  signal: AbortSignal,
  lastEventId?: number,
): Promise<void> {
  const response = await fetch(endpoint(config, `/api/v1/tasks/${encodeURIComponent(taskId)}/events`), {
    headers: {
      ...headers(config),
      Accept: 'text/event-stream',
      ...(lastEventId !== undefined ? { 'Last-Event-ID': String(lastEventId) } : {}),
    },
    credentials: 'include',
    signal,
  });
  if (!response.ok || !response.body) await parseResponse<never>(response);

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? '';
    for (const block of blocks) {
      const lines = block.split(/\r?\n/);
      const type = lines.find((line) => line.startsWith('event:'))?.slice(6).trim() ?? 'message';
      const id = lines.find((line) => line.startsWith('id:'))?.slice(3).trim();
      const eventId = id && /^\d+$/.test(id) ? Number(id) : undefined;
      const data = lines.filter((line) => line.startsWith('data:')).map((line) => line.slice(5).trim()).join('\n');
      if (!data) continue;
      let payload: Omit<TaskEvent, 'type'>;
      try { payload = JSON.parse(data) as Omit<TaskEvent, 'type'>; } catch { continue; }
      onEvent({
        ...(eventId === undefined ? {} : { event_id: eventId }),
        type,
        ...payload,
      });
    }
    if (done) return;
  }
}

export function makeClientRequestId(): string {
  return crypto.randomUUID?.() ?? `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}
