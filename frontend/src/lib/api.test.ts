import { describe, expect, it, vi } from 'vitest';
import {
  cancelTask,
  createConversation,
  getCurrentSession,
  createMessageTask,
  createSession,
  createTask,
  executeModule,
  getServiceReadiness,
  getTask,
  listMessages,
  listTasks,
  listModules,
  listConversations,
  streamTaskEvents,
  uploadAsset,
} from './api';

const config = { baseUrl: 'http://api.test', developmentSessionId: 'session-1', conversationId: 'demo' };
const jsonResponse = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

describe('StarVision API client', () => {
  it.each([
    [200, 'ready'],
    [503, 'not_ready'],
  ] as const)('preserves readiness payloads for HTTP %s', async (status, readiness) => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      status: readiness,
      checks: { worker: readiness },
    }, status));
    vi.stubGlobal('fetch', fetchMock);

    await expect(getServiceReadiness(config)).resolves.toEqual({
      status: readiness,
      checks: { worker: readiness },
    });
    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/health/ready',
      expect.objectContaining({
        credentials: 'include',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
      }),
    );
  });

  it('rejects non-readiness API errors through the shared error envelope', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({
      error: { code: 'INTERNAL_ERROR', message: '服务状态读取失败' },
    }, 500)));

    await expect(getServiceReadiness(config)).rejects.toMatchObject({
      status: 500,
      code: 'INTERNAL_ERROR',
      message: '服务状态读取失败',
    });
  });

  it('reads the current cookie-authenticated session and its existing conversations', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ session_id: 'session-1', locale: 'zh-CN', created_at: 'now', expires_at: 'later' }))
      .mockResolvedValueOnce(jsonResponse({ items: [{ conversation_id: 'cnv_1', title: 'existing', created_at: 'now', updated_at: 'now' }], next_cursor: null, has_more: false }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(getCurrentSession({ baseUrl: 'http://api.test', conversationId: 'demo' })).resolves.toMatchObject({ session_id: 'session-1' });
    await expect(listConversations({ baseUrl: 'http://api.test', conversationId: 'demo' })).resolves.toMatchObject({ items: [{ conversation_id: 'cnv_1' }] });
    expect(fetchMock.mock.calls[0][0]).toBe('http://api.test/api/v1/sessions/current');
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/api/v1/conversations');
    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({ credentials: 'include' }));
  });

  it('lists encoded conversation messages with the requested limit and preserves task ids', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      items: [{
        message_id: 'msg_1',
        role: 'assistant',
        content: 'done',
        assets: [],
        task_id: 'task_1',
        created_at: '2026-08-12T00:00:00Z',
      }],
    }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(listMessages(config, 'conversation/1', 12)).resolves.toMatchObject({
      items: [{ task_id: 'task_1' }],
    });
    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/conversations/conversation%2F1/messages?limit=12',
      expect.objectContaining({
        credentials: 'include',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
      }),
    );
  });

  it('lists owned task snapshots with the requested bounded limit', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      items: [{ task_id: 'task-explicit', source: 'module_execution' }],
    }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(listTasks(config, 12)).resolves.toMatchObject({
      items: [{ task_id: 'task-explicit', source: 'module_execution' }],
    });
    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/tasks?limit=12',
      expect.objectContaining({
        credentials: 'include',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
      }),
    );
  });

  it('creates a task with the backend-required session header and request body', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      task_id: 'task-1', state: 'queued', snapshot_url: '/api/v1/tasks/task-1', events_url: '/api/v1/tasks/task-1/events',
    }), { status: 202 }));
    vi.stubGlobal('fetch', fetchMock);

    await createTask(config, {
      content: '比较两期港区影像', assets: [], clientRequestId: 'request-1',
    });

    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/conversations/demo/messages',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
        credentials: 'include',
      }),
    );
  });

  it('sends a cancellation request to the owned task endpoint', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ task_id: 'task-1', state: 'cancel_requested' })));
    vi.stubGlobal('fetch', fetchMock);

    await cancelTask(config, 'task-1');

    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/tasks/task-1/cancel',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
        credentials: 'include',
      }),
    );
  });

  it('uploads a file then executes one explicit module with asset ids', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ asset_id: 'ast_1', preview_url: '/api/v1/assets/ast_1/preview' }, 201))
      .mockResolvedValueOnce(jsonResponse({ task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events' }, 202));
    vi.stubGlobal('fetch', fetchMock);

    const asset = await uploadAsset(config, new File(['x'], 'image.png', { type: 'image/png' }));
    await executeModule(config, 'scene_classification', {
      clientRequestId: 'req-1',
      conversationId: 'demo',
      content: '识别这张遥感影像中的场景',
      assets: [{ asset_id: asset.asset_id, role: 'image' }],
      parameters: { top_k: 5 },
    });

    expect(fetchMock.mock.calls[0][0]).toBe('http://api.test/api/v1/assets');
    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({
      method: 'POST',
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
      body: expect.any(FormData),
    }));
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/api/v1/modules/scene_classification/executions');
    expect(fetchMock.mock.calls[1][1]).toEqual(expect.objectContaining({
      method: 'POST',
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1', 'Content-Type': 'application/json' }),
      body: JSON.stringify({
        client_request_id: 'req-1',
        conversation_id: 'demo',
        content: '识别这张遥感影像中的场景',
        assets: [{ asset_id: 'ast_1', role: 'image' }],
        parameters: { top_k: 5 },
      }),
    }));
  });

  it('creates a session and conversation before sending an automatic task', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ session_id: 'session-1', locale: 'zh-CN', created_at: 'now', expires_at: 'later' }, 201))
      .mockResolvedValueOnce(jsonResponse({ conversation_id: 'cnv_1', title: '港区变化', created_at: 'now', updated_at: 'now' }, 201))
      .mockResolvedValueOnce(jsonResponse({ task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events' }, 202));
    vi.stubGlobal('fetch', fetchMock);

    await createSession(config);
    const conversation = await createConversation(config, '港区变化');
    await createMessageTask({ ...config, conversationId: conversation.conversation_id }, {
      content: '比较两期港区影像',
      clientRequestId: 'req-1',
      assets: [
        { asset_id: 'ast_before', role: 'image_t1' },
        { asset_id: 'ast_after', role: 'image_t2' },
      ],
    });

    expect(fetchMock.mock.calls[0]).toEqual([
      'http://api.test/api/v1/sessions',
      expect.objectContaining({
        method: 'POST',
        credentials: 'include',
        headers: expect.objectContaining({ 'X-Session-ID': 'session-1', 'Content-Type': 'application/json' }),
        body: JSON.stringify({ client_name: 'starvision-web', locale: 'zh-CN' }),
      }),
    ]);
    expect(fetchMock.mock.calls[1][0]).toBe('http://api.test/api/v1/conversations');
    expect(fetchMock.mock.calls[2]).toEqual([
      'http://api.test/api/v1/conversations/cnv_1/messages',
      expect.objectContaining({
        method: 'POST',
        credentials: 'include',
        body: expect.any(String),
      }),
    ]);
    expect(JSON.parse(fetchMock.mock.calls[2][1].body as string)).toEqual({
          content: '比较两期港区影像',
          client_request_id: 'req-1',
          response_language: 'auto',
          assets: [
            { asset_id: 'ast_before', role: 'image_t1' },
            { asset_id: 'ast_after', role: 'image_t2' },
          ],
        });
  });

  it('lists the backend module catalog for the current session', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [{ name: 'visual_qa', enabled: true }] }));
    vi.stubGlobal('fetch', fetchMock);

    await expect(listModules(config)).resolves.toEqual({ items: [{ name: 'visual_qa', enabled: true }] });
    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/modules', expect.objectContaining({
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1' }),
    }));
  });

  it('keeps an API error envelope message visible to callers', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ error: { message: '缺少目标类型' } }, 422)));

    await expect(executeModule(config, 'object_counting', {
      clientRequestId: 'r', assets: [], parameters: {},
    })).rejects.toThrow('缺少目标类型');
  });

  it('omits conversation_id when an explicit module execution has no conversation', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({
      task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events',
    }, 202));
    vi.stubGlobal('fetch', fetchMock);

    await executeModule(config, 'scene_classification', {
      clientRequestId: 'req-1',
      assets: [{ asset_id: 'ast_1', role: 'image' }],
      parameters: {},
    });

    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string)).toEqual({
      client_request_id: 'req-1',
      assets: [{ asset_id: 'ast_1', role: 'image' }],
      parameters: {},
    });
  });

  it('uses the session cookie without sending a development session header', async () => {
    const cookieConfig = { baseUrl: 'http://api.test', conversationId: 'demo' };
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ asset_id: 'ast_1', preview_url: '/api/v1/assets/ast_1/preview' }, 201))
      .mockResolvedValueOnce(jsonResponse({ task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events' }, 202));
    vi.stubGlobal('fetch', fetchMock);

    await uploadAsset(cookieConfig, new File(['x'], 'image.png', { type: 'image/png' }));
    await executeModule(cookieConfig, 'scene_classification', {
      clientRequestId: 'req-1', assets: [{ asset_id: 'ast_1', role: 'image' }], parameters: {},
    });

    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({ credentials: 'include' }));
    expect(fetchMock.mock.calls[1][1]).toEqual(expect.objectContaining({ credentials: 'include' }));
    expect(fetchMock.mock.calls[0][1].headers).not.toHaveProperty('X-Session-ID');
    expect(fetchMock.mock.calls[1][1].headers).not.toHaveProperty('X-Session-ID');
  });

  it('does not send the deprecated sessionId header in cookie authentication mode', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [] }));
    vi.stubGlobal('fetch', fetchMock);

    await listModules({ baseUrl: 'http://api.test', conversationId: 'demo', sessionId: 'local-demo-session' });

    expect(fetchMock.mock.calls[0][1]).toEqual(expect.objectContaining({ credentials: 'include' }));
    expect(fetchMock.mock.calls[0][1].headers).not.toHaveProperty('X-Session-ID');
  });

  it('preserves optional accepted-task and task-snapshot fields returned by the backend', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({
        task_id: 'tsk_1', state: 'queued', snapshot_url: '/api/v1/tasks/tsk_1', events_url: '/api/v1/tasks/tsk_1/events',
        cancel_url: '/api/v1/tasks/tsk_1/cancel', submitted_at: '2026-08-08T00:00:00Z',
      }, 202))
      .mockResolvedValueOnce(jsonResponse({
        task_id: 'tsk_1', conversation_id: 'demo', content: '说明港区变化', assets: [], state: 'completed', stage: 'completed',
        cancel_requested: false, created_at: '2026-08-08T00:00:00Z', updated_at: '2026-08-08T00:01:00Z', result: {},
        source: 'module', requested_module: 'change_detection', parameters: { threshold: 0.4 }, retry_of_task_id: 'tsk_0',
        retry_mode: 'failed_steps', plan: [{ step_id: 'step_1', tool_name: 'change_detection' }],
      }));
    vi.stubGlobal('fetch', fetchMock);

    const accepted = await createMessageTask(config, { content: '说明港区变化', assets: [], clientRequestId: 'req-1' });
    const snapshot = await getTask(config, 'tsk_1');

    expect(accepted).toMatchObject({
      cancel_url: '/api/v1/tasks/tsk_1/cancel', submitted_at: '2026-08-08T00:00:00Z',
    });
    expect(snapshot).toMatchObject({
      source: 'module', requested_module: 'change_detection', parameters: { threshold: 0.4 },
      retry_of_task_id: 'tsk_0', retry_mode: 'failed_steps', plan: [{ step_id: 'step_1', tool_name: 'change_detection' }],
    });
  });

  it('streams fragmented SSE events with ids and ignores malformed event data', async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('id: 12\nevent: task_started\ndata: {"state":"running"'));
        controller.enqueue(encoder.encode('}\n\nid: 13\nevent: broken\ndata: {not-json}\n\nid: 14\nevent: task_completed\ndata: {"state":"completed"}\n\n'));
        controller.close();
      },
    });
    const fetchMock = vi.fn().mockResolvedValue(new Response(body, { status: 200 }));
    vi.stubGlobal('fetch', fetchMock);
    const events: Array<Record<string, unknown>> = [];

    await streamTaskEvents(config, 'tsk_1', (event) => events.push(event), new AbortController().signal, 0);

    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/tasks/tsk_1/events', expect.objectContaining({
      credentials: 'include',
      headers: expect.objectContaining({ 'X-Session-ID': 'session-1', 'Last-Event-ID': '0' }),
    }));
    expect(events).toEqual([
      { event_id: 12, type: 'task_started', state: 'running' },
      { event_id: 14, type: 'task_completed', state: 'completed' },
    ]);
  });

  it('surfaces an ErrorEnvelope when the SSE endpoint rejects the request', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({ error: { message: '任务不存在' } }, 404)));

    await expect(streamTaskEvents(config, 'missing', () => {}, new AbortController().signal))
      .rejects.toThrow('任务不存在');
  });

  it('propagates errors thrown by an SSE event consumer', async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode('event: task_started\ndata: {"state":"running"}\n\n'));
        controller.close();
      },
    });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(body, { status: 200 })));

    await expect(streamTaskEvents(config, 'tsk_1', () => {
      throw new Error('consumer failed');
    }, new AbortController().signal)).rejects.toThrow('consumer failed');
  });

  it('keeps full ErrorEnvelope fields on ApiError', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse({
      error: {
        code: 'QUEUE_FULL', message: '任务队列已满', details: { queue_limit: 8 },
        request_id: 'req_backend_1', retryable: true,
      },
    }, 429)));

    await expect(executeModule(config, 'object_counting', {
      clientRequestId: 'r', assets: [], parameters: {},
    })).rejects.toMatchObject({
      status: 429,
      code: 'QUEUE_FULL',
      details: { queue_limit: 8 },
      requestId: 'req_backend_1',
      retryable: true,
      message: '任务队列已满',
    });
  });
});
