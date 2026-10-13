import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import App from './App';

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const session = { session_id: 'session-live', locale: 'zh-CN', created_at: 'now', expires_at: 'later' };
const conversation = { conversation_id: 'cnv-live', title: 'StarVision 首页', created_at: 'now', updated_at: 'now' };
const accepted = (taskId: string) => ({ task_id: taskId, state: 'queued', snapshot_url: `/api/v1/tasks/${taskId}`, events_url: `/api/v1/tasks/${taskId}/events` });
const enabledImageCaptioningCatalog = { items: [{ name: 'image_captioning', display_name: '影像描述', enabled: true, runtime_state: 'unloaded' }] };
const snapshot = (taskId: string, state = 'completed', result: Record<string, unknown> = {}) => ({
  task_id: taskId, conversation_id: 'cnv-live', content: 'describe image', assets: [], state, stage: state,
  cancel_requested: false, created_at: 'now', updated_at: 'now', result, source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
});

function sse(block: string) {
  const encoder = new TextEncoder();
  return new Response(new ReadableStream<Uint8Array>({ start(controller) { controller.enqueue(encoder.encode(block)); controller.close(); } }), { status: 200 });
}

function openSse() { return new Response(new ReadableStream<Uint8Array>({ start() {} }), { status: 200 }); }
function openSseWithEvent(block: string) {
  const encoder = new TextEncoder();
  let close: () => void = () => {};
  const response = new Response(new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(block));
      close = () => controller.close();
    },
  }), { status: 200 });
  return { response, close };
}
function urlOf(input: RequestInfo | URL) { return String(input); }
function methodOf(init: RequestInit | undefined) { return init?.method ?? 'GET'; }

function selectModule(container: HTMLElement, moduleName: string) {
  fireEvent.change(container.querySelector<HTMLSelectElement>('select[name="module"]')!, { target: { value: moduleName } });
}
function upload(container: HTMLElement, files: File[]) {
  fireEvent.change(container.querySelector<HTMLInputElement>('input[type="file"]')!, { target: { files } });
}
function send(container: HTMLElement, content: string) {
  fireEvent.change(container.querySelector<HTMLTextAreaElement>('textarea')!, { target: { value: content } });
  fireEvent.click(container.querySelector<HTMLButtonElement>('button.send-task-button')!);
}

async function submitImageCaptioning(container: HTMLElement) {
  await waitFor(() => expect(container.querySelector('select[name="module"]')).toBeTruthy());
  selectModule(container, 'image_captioning');
  upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
  send(container, 'describe image');
}

function freshBackend(taskId: string) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = urlOf(input);
    if (url.endsWith('/api/v1/sessions/current')) return response({ error: { message: '会话不存在' } }, 401);
    if (url.endsWith('/api/v1/sessions')) return response(session, 201);
    if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [], next_cursor: null, has_more: false });
    if (url.endsWith('/api/v1/conversations')) return response(conversation, 201);
    if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
    if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
    if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
    if (url.includes('/executions') || url.includes('/messages')) return response(accepted(taskId), 202);
    if (url.endsWith(`/api/v1/tasks/${taskId}`)) return response(snapshot(taskId));
    throw new Error(`unexpected request ${url}`);
  });
}

function existingSessionBackend(taskId: string) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = urlOf(input);
    if (url.endsWith('/api/v1/sessions/current')) return response(session);
    if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
    if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
    if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
    if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
    if (url.includes('/messages')) return response(accepted(taskId), 202);
    if (url.endsWith(`/api/v1/tasks/${taskId}`)) return response(snapshot(taskId));
    throw new Error(`unexpected request ${url}`);
  });
}

describe('StarVision front-end task workflow', () => {
  it('restores the newest active task and its SSE stream after a browser refresh', async () => {
    let taskReads = 0;
    let streamReads = 0;
    const active = {
      ...snapshot('task-restored', 'running'),
      content: '恢复刷新前的港区分析',
      updated_at: '2026-08-16T04:00:00Z',
    };
    const completed = {
      ...snapshot('task-completed', 'completed'),
      updated_at: '2026-08-16T03:00:00Z',
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/health/ready')) return response({ status: 'ready', checks: { worker: 'ready' } });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [active, completed] });
      if (url.endsWith('/api/v1/tasks/task-restored')) {
        taskReads += 1;
        return response(taskReads === 1 ? active : { ...active, state: 'completed', stage: 'completed' });
      }
      if (url.endsWith('/api/v1/tasks/task-restored/events')) {
        streamReads += 1;
        return sse('id: 1\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    await waitFor(() => expect(streamReads).toBe(1));
    expect((await screen.findAllByText('恢复刷新前的港区分析')).length).toBeGreaterThan(0);
    expect(window.location.pathname).toBe('/');
    expect(taskReads).toBeGreaterThanOrEqual(2);
  });

  it.each([
    [200, 'ready', '服务已连接'],
    [503, 'not_ready', 'Worker 未就绪'],
  ] as const)('maps readiness HTTP %s to %s', async (status, readiness, expectedLabel) => {
    let readinessReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/health/ready')) {
        readinessReads += 1;
        return response({ status: readiness, checks: { worker: readiness } }, status);
      }
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);

    expect(await screen.findByText(expectedLabel)).toBeTruthy();
    expect(readinessReads).toBe(1);
  });

  it('refreshes readiness when the resource bay refreshes runtime status', async () => {
    let readinessReads = 0;
    let moduleReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/health/ready')) {
        readinessReads += 1;
        return readinessReads === 1
          ? response({ status: 'not_ready', checks: { worker: 'not_ready' } }, 503)
          : response({ status: 'ready', checks: { worker: 'ready' } });
      }
      if (url.endsWith('/api/v1/modules')) {
        moduleReads += 1;
        return response(enabledImageCaptioningCatalog);
      }
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    expect(await screen.findByText('Worker 未就绪')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));

    expect(await screen.findByText('服务已连接')).toBeTruthy();
    expect(readinessReads).toBe(2);
    expect(moduleReads).toBe(2);
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(readinessReads).toBe(2);
  });

  it('retries a failed module catalog when the resource bay is opened', async () => {
    let moduleReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/health/ready')) return response({ status: 'ready', checks: { worker: 'ready' } });
      if (url.endsWith('/api/v1/modules')) {
        moduleReads += 1;
        if (moduleReads === 1) return response({ error: { code: 'TEMPORARY', message: '模块目录暂不可用' } }, 503);
        return response(enabledImageCaptioningCatalog);
      }
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<App />);
    expect(await screen.findByText('模块目录暂不可用')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));

    await waitFor(() => expect(moduleReads).toBe(2));
    expect(await screen.findByText('image_captioning')).toBeTruthy();
  });

  it('shows the API as unavailable when session bootstrap fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('network offline')));

    render(<App />);

    expect(await screen.findByText('服务不可用')).toBeTruthy();
  });

  afterEach(() => { vi.unstubAllGlobals(); window.history.replaceState({}, '', '/'); });

  it('loads live modules and newest explicit tasks without depending on message task ids', async () => {
    const conversations = [
      { ...conversation, conversation_id: 'cnv-a' },
      { ...conversation, conversation_id: 'cnv-b', title: '第二会话' },
      { ...conversation, conversation_id: 'cnv-failed', title: '不可用会话' },
    ];
    const snapshots = {
      'task-old': { ...snapshot('task-old'), content: '较早任务', updated_at: '2026-08-10T08:00:00Z' },
      'task-new': { ...snapshot('task-new'), content: '最新任务', assets: [{ asset_id: 'asset/a b', role: 'image' }], updated_at: '2026-08-12T08:00:00Z' },
      'task-mid': { ...snapshot('task-mid'), content: 'module:visual_grounding', requested_module: 'visual_grounding', parameters: { referring_expression: '定位影像中的红色车辆' }, updated_at: '2026-08-11T08:00:00Z' },
    } as const;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: conversations });
      if (url.endsWith('/api/v1/modules')) return response({ items: [{ name: 'image_captioning', display_name: '影像描述', enabled: true, runtime_state: 'ready' }] });
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [snapshots['task-old'], snapshots['task-new'], snapshots['task-mid']] });
      if (url.includes('/conversations/cnv-a/messages')) return response({ items: [] });
      const taskId = Object.keys(snapshots).find((id) => url.endsWith(`/api/v1/tasks/${id}`));
      if (taskId) return response(snapshots[taskId as keyof typeof snapshots]);
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);

    expect((await screen.findAllByText('最新任务')).length).toBeGreaterThan(0);
    expect(screen.getByText('定位影像中的红色车辆')).toBeTruthy();
    expect(screen.queryByText('module:visual_grounding')).toBeNull();
    expect(screen.getByText('较早任务')).toBeTruthy();
    expect(screen.queryByText('港区变化检测')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /查看全部对话/ }));
    const dialog = await screen.findByRole('dialog', { name: '资源舱' });
    expect(within(dialog).getByRole('tab', { name: '历史任务' }).getAttribute('aria-selected')).toBe('true');
    const historyButtons = within(dialog).getAllByRole('button', { name: /打开任务/ });
    expect(historyButtons.map((button) => button.textContent)).toEqual([
      expect.stringContaining('最新任务'),
      expect.stringContaining('定位影像中的红色车辆'),
      expect.stringContaining('较早任务'),
    ]);
    expect(historyButtons).toHaveLength(3);
    expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/api/v1/modules'))).toBe(true);

    fireEvent.click(historyButtons[0]);
    await waitFor(() => expect(screen.getAllByText('最新任务').length).toBeGreaterThan(0));
    expect(window.location.pathname).toBe('/');
    expect(screen.getByLabelText('任务导航')).toBeTruthy();
    const taskReadsBeforeSameSelection = fetchMock.mock.calls.filter(([url]) => urlOf(url).endsWith('/api/v1/tasks/task-new')).length;
    expect(document.querySelector('.hero-card p')?.textContent).toBe('最新任务');

    fireEvent.click(within(dialog).getByRole('button', { name: /最新任务.*打开任务/ }));

    expect(document.querySelector('.hero-card p')?.textContent).toBe('最新任务');
    expect(fetchMock.mock.calls.filter(([url]) => urlOf(url).endsWith('/api/v1/tasks/task-new'))).toHaveLength(taskReadsBeforeSameSelection);
    fireEvent.click(within(dialog).getByRole('tab', { name: '当前影像' }));
    expect(screen.getByRole('img', { name: '未命名影像' }).getAttribute('src')).toBe('/api/v1/assets/asset%2Fa%20b/preview');
  });

  it('keeps the home workspace usable when the module catalog fails', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) return response({ error: { message: '模块目录离线' } }, 503);
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);

    expect(await screen.findByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
    await screen.findByText(/模块目录不可用/);
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    const dialog = await screen.findByRole('dialog', { name: '资源舱' });
    expect((await within(dialog).findByRole('alert')).textContent).toContain('模块目录离线');
  });

  it('shows local pending evidence, revokes replaced URLs, and removes it on reset', async () => {
    const fetchMock = existingSessionBackend('unused');
    vi.stubGlobal('fetch', fetchMock);
    const createObjectURL = vi.fn().mockReturnValueOnce('blob:first').mockReturnValueOnce('blob:second');
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: revokeObjectURL });
    const { container, unmount } = render(<App />);
    await screen.findByRole('textbox', { name: '遥感任务描述' });

    upload(container, [new File(['one'], 'first.png', { type: 'image/png' })]);
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getAllByText('first.png').length).toBeGreaterThan(0);
    expect(screen.getAllByText('待上传').length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('button', { name: '关闭资源舱' }));
    fireEvent.click(screen.getByRole('button', { name: '更换' }));
    upload(container, [new File(['two'], 'second.png', { type: 'image/png' })]);
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:first');
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    expect(screen.getByText('当前没有可展示的影像证据。')).toBeTruthy();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:second');
    unmount();
  });

  it('preserves conversation evidence while editing and isolates a selected task to its snapshot assets', async () => {
    const currentSnapshot = { ...snapshot('task-evidence'), content: '证据任务', assets: [{ asset_id: 'persisted-new', role: 'image', original_filename: 'persisted-new.tif' }], updated_at: '2026-08-12T09:00:00Z' };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) return response({ items: [] });
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [currentSnapshot] });
      if (url.includes('/conversations/cnv-live/messages')) return response({ items: [{ task_id: 'task-evidence', assets: [{ asset_id: 'persisted-old', role: 'image', original_filename: 'persisted-old.tif' }, { asset_id: 'persisted-old', role: 'image', original_filename: 'persisted-old.tif' }, { asset_id: 'temporal-context', role: 'image_t1', original_filename: 'temporal-context.tif' }] }] });
      if (url.endsWith('/api/v1/tasks/task-evidence')) return response(currentSnapshot);
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn().mockReturnValue('blob:local') });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() });
    const { container } = render(<App />);
    await screen.findByRole('textbox', { name: '遥感任务描述' });
    upload(container, [new File(['local'], 'local.png', { type: 'image/png' })]);
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    await screen.findByText('persisted-old.tif');
    expect(screen.getAllByText('persisted-old.tif')).toHaveLength(1);
    expect(screen.getByText('temporal-context.tif')).toBeTruthy();
    expect(screen.getByRole('tabpanel').textContent).not.toContain('local.png');

    fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
    expect((await screen.findAllByText('证据任务')).length).toBeGreaterThan(0);
    fireEvent.click(within(screen.getByRole('dialog', { name: '资源舱' })).getByRole('button', { name: /证据任务.*打开任务/ }));
    await waitFor(() => expect(screen.getByText('persisted-new.tif')).toBeTruthy());
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getByRole('tabpanel').textContent).not.toContain('persisted-old.tif');
    expect(screen.getByRole('tabpanel').textContent).not.toContain('local.png');
    expect(screen.getByRole('tabpanel').textContent).not.toContain('temporal-context.tif');
    expect(screen.getByRole('tabpanel').textContent?.match(/persisted-new\.tif/g)).toHaveLength(1);
  });

  it('does not merge bootstrap conversation evidence into a task selected from another conversation', async () => {
    const foreignTask = {
      ...snapshot('task-foreign'),
      conversation_id: 'cnv-foreign',
      content: '跨会话历史任务',
      assets: [{ asset_id: 'foreign-image', role: 'image', original_filename: 'foreign-image.tif' }],
      updated_at: '2026-08-12T10:00:00Z',
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) return response({ items: [] });
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [foreignTask] });
      if (url.includes('/conversations/cnv-live/messages')) return response({ items: [{ assets: [{ asset_id: 'home-context', role: 'image_t1', original_filename: 'home-context.tif' }] }] });
      if (url.endsWith('/api/v1/tasks/task-foreign')) return response(foreignTask);
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);

    await screen.findByRole('textbox', { name: '遥感任务描述' });
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(await screen.findByText('home-context.tif')).toBeTruthy();

    fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: '资源舱' })).getByRole('button', { name: /跨会话历史任务.*打开任务/ }));
    await waitFor(() => expect(screen.getByText('foreign-image.tif')).toBeTruthy());
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getByRole('tabpanel').textContent).not.toContain('home-context.tif');
    expect(screen.getByRole('tabpanel').textContent).toContain('foreign-image.tif');
  });

  it('recovers a failed module catalog when the resource bay opens', async () => {
    let moduleReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) {
        moduleReads += 1;
        return moduleReads === 1 ? response({ error: { message: '模块目录离线' } }, 503) : response({ items: [{ name: 'visual_qa', enabled: true, runtime_state: 'ready' }] });
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await screen.findByRole('textbox', { name: '遥感任务描述' });
    selectModule(container, 'visual_qa');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    fireEvent.change(container.querySelector<HTMLTextAreaElement>('textarea')!, { target: { value: 'what is visible?' } });
    await waitFor(() => expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(true));
    expect(screen.getByText(/模块目录不可用/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    expect(await screen.findByText('visual_qa')).toBeTruthy();
    await waitFor(() => expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(false));
    expect(moduleReads).toBe(2);
  });

  it('creates a session and conversation only after no current session exists', async () => {
    const fetchMock = freshBackend('task-1');
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await waitFor(() => expect(fetchMock.mock.calls.some(([url, init]) => urlOf(url).endsWith('/api/v1/conversations') && methodOf(init) === 'POST')).toBe(true));
    selectModule(container, 'image_captioning');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'describe image');

    await waitFor(() => expect(document.querySelector('.hero-card p')?.textContent).toBe('describe image'));
    expect(window.location.pathname).toBe('/');
    expect(screen.getByLabelText('StarVision 工作台')).toBeTruthy();
    expect(screen.getByText('新建遥感任务')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    expect(window.location.pathname).toBe('/');
    expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
    const execution = fetchMock.mock.calls.find(([url]) => urlOf(url).includes('/modules/image_captioning/executions')) as unknown as [RequestInfo | URL, RequestInit];
    expect(JSON.parse(execution[1].body as string)).toMatchObject({ conversation_id: 'cnv-live', content: 'describe image', assets: [{ asset_id: 'asset-1', role: 'image' }] });
    expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/api/v1/sessions/current'))).toBe(true);
    expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/api/v1/sessions'))).toBe(true);
  });

  it('refreshes shared recent tasks once after acceptance and once at terminal sync', async () => {
    const fetchMock = freshBackend('task-refresh');
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await submitImageCaptioning(container);
    await screen.findByText('describe image');

    await waitFor(() => expect(fetchMock.mock.calls.filter(([url]) => urlOf(url).endsWith('/api/v1/tasks?limit=20'))).toHaveLength(3));
  });

  it('refreshes module runtime state at bounded task lifecycle and ResourceBay boundaries', async () => {
    let moduleReads = 0;
    let taskReads = 0;
    let releaseTerminal!: (value: Response) => void;
    const terminalStream = new Promise<Response>((resolve) => { releaseTerminal = resolve; });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) {
        moduleReads += 1;
        const runtimeState = moduleReads === 1 ? 'unloaded' : moduleReads === 2 ? 'busy' : 'ready';
        return response({ items: [{ name: 'image_captioning', display_name: '影像描述', enabled: true, runtime_state: runtimeState }] });
      }
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-module-refresh'), 202);
      if (url.endsWith('/api/v1/tasks/task-module-refresh')) {
        taskReads += 1;
        return response(snapshot('task-module-refresh', taskReads === 1 ? 'running' : 'completed'));
      }
      if (url.endsWith('/api/v1/tasks/task-module-refresh/events')) return terminalStream;
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await waitFor(() => expect(moduleReads).toBe(1));

    await submitImageCaptioning(container);
    await waitFor(() => expect(moduleReads).toBe(2));
    expect(container.querySelector('.resource-state--busy')).toBeTruthy();

    releaseTerminal(sse('id: 9\nevent: task_completed\ndata: {"state":"completed"}\n\n'));
    await waitFor(() => expect(moduleReads).toBe(3));
    expect(container.querySelector('.resource-state--ready')).toBeTruthy();

    fireEvent.click(container.querySelector<HTMLButtonElement>('.resource-button')!);
    await waitFor(() => expect(moduleReads).toBe(4));
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(moduleReads).toBe(4);
  });

  it('restores a cookie session and existing conversation without overwriting either on refresh', async () => {
    const fetchMock = existingSessionBackend('task-auto');
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await waitFor(() => expect(fetchMock.mock.calls.some(([url, init]) => urlOf(url).endsWith('/api/v1/conversations') && methodOf(init) === 'GET')).toBe(true));
    selectModule(container, 'auto');
    upload(container, [new File(['scene'], 'scene.png', { type: 'image/png' })]);
    send(container, 'what is visible in this image?');

    await waitFor(() => expect(document.querySelector('.hero-card p')?.textContent).toBe('what is visible in this image?'));
    expect(window.location.pathname).toBe('/');
    expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/api/v1/sessions'))).toBe(false);
    expect(fetchMock.mock.calls.some(([url, init]) => urlOf(url).endsWith('/api/v1/conversations') && methodOf(init) === 'POST')).toBe(false);
    expect(fetchMock.mock.calls.some(([url]) => urlOf(url).includes('/conversations/cnv-live/messages'))).toBe(true);
  });

  it('recovers an authoritative final snapshot after terminal SSE and keeps the event id on reconnect', async () => {
    let taskReads = 0;
    let streamReads = 0;
    const finalOutcome = { response: '任务完成', results: [{ module_name: 'image_captioning', status: 'success', summary: '完成', data: { caption: '最终权威结果' }, artifacts: [] }] };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-live'), 202);
      if (url.endsWith('/api/v1/tasks/task-live')) {
        taskReads += 1;
        return response(snapshot('task-live', taskReads < 3 ? 'running' : 'completed', taskReads < 3 ? {} : finalOutcome));
      }
      if (url.endsWith('/api/v1/tasks/task-live/events')) {
        streamReads += 1;
        return streamReads === 1 ? sse('id: 7\nevent: task_started\ndata: {"state":"running"}\n\n') : sse('id: 8\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container, findByText } = render(<App />);
    await submitImageCaptioning(container);
    await waitFor(() => expect(streamReads).toBe(2));
    const reconnect = fetchMock.mock.calls.filter(([url]) => urlOf(url).endsWith('/events'))[1] as unknown as [RequestInfo | URL, RequestInit];
    expect(reconnect[1].headers).toMatchObject({ 'Last-Event-ID': '7' });
    await expect(findByText('最终权威结果')).resolves.toBeTruthy();
    expect(taskReads).toBeGreaterThanOrEqual(3);
  });

  it('recovers the result snapshot after a completed step when the terminal SSE event is delayed', async () => {
    let taskReads = 0;
    const stepCompletedStream = openSseWithEvent('id: 8\nevent: step_completed\ndata: {"step_id":"step-1","module_name":"image_captioning"}\n\n');
    const finalOutcome = { response: '任务完成', results: [{ module_name: 'image_captioning', status: 'success', summary: '完成', data: { caption: '步骤完成后的权威结果' }, artifacts: [] }] };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-step-completed'), 202);
      if (url.endsWith('/api/v1/tasks/task-step-completed')) {
        taskReads += 1;
        return response(snapshot('task-step-completed', taskReads === 1 ? 'running' : 'completed', taskReads === 1 ? {} : finalOutcome));
      }
      if (url.endsWith('/api/v1/tasks/task-step-completed/events')) return stepCompletedStream.response;
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container, findByText } = render(<App />);
    await submitImageCaptioning(container);

    try {
      await expect(findByText('步骤完成后的权威结果')).resolves.toBeTruthy();
      expect(taskReads).toBeGreaterThanOrEqual(2);
    } finally {
      stepCompletedStream.close();
    }
  });

  it('reconnects once after a non-abort SSE network error', async () => {
    let taskReads = 0;
    let streamReads = 0;
    const finalOutcome = { response: '任务完成', results: [{ module_name: 'image_captioning', status: 'success', summary: '完成', data: { caption: '重连后的权威结果' }, artifacts: [] }] };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-reconnect'), 202);
      if (url.endsWith('/api/v1/tasks/task-reconnect')) {
        taskReads += 1;
        return response(snapshot('task-reconnect', taskReads < 3 ? 'running' : 'completed', taskReads < 3 ? {} : finalOutcome));
      }
      if (url.endsWith('/api/v1/tasks/task-reconnect/events')) {
        streamReads += 1;
        if (streamReads === 1) throw new Error('network disconnected');
        return sse('id: 8\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container, findByText } = render(<App />);
    await submitImageCaptioning(container);
    await waitFor(() => expect(streamReads).toBe(2));
    await expect(findByText('重连后的权威结果')).resolves.toBeTruthy();
    expect(taskReads).toBeGreaterThanOrEqual(3);
  });

  it('stops after the reconnect budget when consecutive EOF snapshots remain nonterminal', async () => {
    let streamReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-eof'), 202);
      if (url.endsWith('/api/v1/tasks/task-eof')) return response(snapshot('task-eof', 'running'));
      if (url.endsWith('/api/v1/tasks/task-eof/events')) {
        streamReads += 1;
        if (streamReads === 1) return sse('id: 7\nevent: task_started\ndata: {"state":"running"}\n\n');
        if (streamReads === 2) return sse('id: 8\nevent: task_started\ndata: {"state":"running"}\n\n');
        return openSse();
      }
      throw new Error('unexpected request');
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container, findByText } = render(<App />);
    await submitImageCaptioning(container);
    await expect(findByText('任务状态流重连失败，已回读最新任务快照。')).resolves.toBeTruthy();
    expect(streamReads).toBe(2);
    const reconnect = fetchMock.mock.calls.filter(([url]) => urlOf(url).endsWith('/events'))[1] as unknown as [RequestInfo | URL, RequestInit];
    expect(reconnect[1].headers).toMatchObject({ 'Last-Event-ID': '7' });
  });

  it('does not reconnect the event stream after a cancellation event', async () => {
    let streamReads = 0;
    let taskReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-cancelled'), 202);
      if (url.endsWith('/api/v1/tasks/task-cancelled')) {
        taskReads += 1;
        return response(snapshot('task-cancelled', taskReads === 1 ? 'running' : 'cancel_requested'));
      }
      if (url.endsWith('/api/v1/tasks/task-cancelled/events')) {
        streamReads += 1;
        return sse('id: 4\nevent: task_cancelled\ndata: {"state":"cancel_requested"}\n\n');
      }
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await submitImageCaptioning(container);
    await waitFor(() => expect(streamReads).toBe(1));
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(streamReads).toBe(1);
  });

  it('refreshes recent tasks once when the authoritative snapshot first becomes terminal', async () => {
    let taskReads = 0;
    let historyReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/tasks?limit=20')) { historyReads += 1; return response({ items: [] }); }
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-terminal-refresh'), 202);
      if (url.endsWith('/api/v1/tasks/task-terminal-refresh')) {
        taskReads += 1;
        return response(snapshot('task-terminal-refresh', taskReads === 1 ? 'running' : 'completed'));
      }
      if (url.endsWith('/api/v1/tasks/task-terminal-refresh/events')) return sse('id: 9\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await submitImageCaptioning(container);

    await waitFor(() => expect(historyReads).toBe(3));
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(historyReads).toBe(3);
  });

  it('ignores a late final authoritative read from a previously selected task', async () => {
    let oldReads = 0;
    let releaseOldFinal!: (value: Response) => void;
    const oldFinal = new Promise<Response>((resolve) => { releaseOldFinal = resolve; });
    const oldTask = { ...snapshot('task-old-final', 'running'), content: '旧任务' };
    const newTask = { ...snapshot('task-new-current', 'running'), content: '新任务' };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) return response({ items: [] });
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [oldTask, newTask] });
      if (url.includes('/conversations/cnv-live/messages')) return response({ items: [] });
      if (url.endsWith('/api/v1/tasks/task-old-final')) {
        oldReads += 1;
        if (oldReads === 1) return response(oldTask);
        if (oldReads === 2) return response({ ...oldTask, state: 'completed', stage: 'completed' });
        return oldFinal;
      }
      if (url.endsWith('/api/v1/tasks/task-old-final/events')) return sse('id: 4\nevent: task_completed\ndata: {"state":"completed"}\n\n');
      if (url.endsWith('/api/v1/tasks/task-new-current')) return response(newTask);
      if (url.endsWith('/api/v1/tasks/task-new-current/events')) return openSse();
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    render(<App />);
    const oldButton = await screen.findByRole('button', { name: /旧任务.*打开任务/ });
    fireEvent.click(oldButton);
    await waitFor(() => expect(oldReads).toBe(3));
    fireEvent.click(screen.getByRole('button', { name: /新任务.*打开任务/ }));
    await screen.findByText('新任务');

    releaseOldFinal(response({ ...snapshot('task-old-final', 'completed'), content: '旧任务最终覆盖' }));
    await new Promise((resolve) => setTimeout(resolve, 25));

    expect(screen.queryByText('旧任务最终覆盖')).toBeNull();
    expect(screen.getAllByText('新任务').length).toBeGreaterThan(0);
  });

  it('cancels a running backend task through its owned task endpoint', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-cancel'), 202);
      if (url.endsWith('/api/v1/tasks/task-cancel')) return response(snapshot('task-cancel', 'running'));
      if (url.endsWith('/api/v1/tasks/task-cancel/events')) return openSse();
      if (url.endsWith('/api/v1/tasks/task-cancel/cancel')) return response({ ...snapshot('task-cancel', 'cancel_requested'), cancel_requested: true });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await submitImageCaptioning(container);
    let stop: HTMLButtonElement | null = null;
    await waitFor(() => { stop = container.querySelector<HTMLButtonElement>('button.stop-task-button'); expect(stop?.disabled).toBe(false); });
    fireEvent.click(stop!);
    await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/tasks/task-cancel/cancel'))).toBe(true));
  });

  it('refreshes busy module state exactly once after an immediate terminal cancellation', async () => {
    let moduleReads = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation] });
      if (url.endsWith('/api/v1/modules')) {
        moduleReads += 1;
        const runtimeState = moduleReads === 1 ? 'unloaded' : moduleReads === 2 ? 'busy' : 'ready';
        return response({ items: [{ name: 'image_captioning', enabled: true, runtime_state: runtimeState }] });
      }
      if (url.endsWith('/api/v1/tasks?limit=20')) return response({ items: [] });
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return response(accepted('task-cancel-terminal'), 202);
      if (url.endsWith('/api/v1/tasks/task-cancel-terminal')) return response(snapshot('task-cancel-terminal', 'running'));
      if (url.endsWith('/api/v1/tasks/task-cancel-terminal/events')) return openSse();
      if (url.endsWith('/api/v1/tasks/task-cancel-terminal/cancel')) return response({ ...snapshot('task-cancel-terminal', 'cancelled'), cancel_requested: true });
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);
    const { container } = render(<App />);
    await submitImageCaptioning(container);
    await waitFor(() => expect(moduleReads).toBe(2));
    expect(container.querySelector('.resource-state--busy')).toBeTruthy();
    const stop = await waitFor(() => {
      const button = container.querySelector<HTMLButtonElement>('button.stop-task-button');
      expect(button?.disabled).toBe(false);
      return button!;
    });

    fireEvent.click(stop);

    await waitFor(() => expect(moduleReads).toBe(3));
    expect(container.querySelector('.resource-state--ready')).toBeTruthy();
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(moduleReads).toBe(3);
  });

  it('ignores a late cancellation response after starting a new task', async () => {
    let executionCount = 0;
    let releaseCancellation!: (value: Response) => void;
    const cancellation = new Promise<Response>((resolve) => { releaseCancellation = resolve; });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) {
        executionCount += 1;
        return response(accepted(executionCount === 1 ? 'task-cancel-late' : 'task-after-cancel'), 202);
      }
      if (url.endsWith('/api/v1/tasks/task-cancel-late')) return response(snapshot('task-cancel-late', 'running'));
      if (url.endsWith('/api/v1/tasks/task-cancel-late/events')) return openSse();
      if (url.endsWith('/api/v1/tasks/task-cancel-late/cancel')) return cancellation;
      if (url.endsWith('/api/v1/tasks/task-after-cancel')) return response({ ...snapshot('task-after-cancel', 'running'), content: 'new instruction' });
      if (url.endsWith('/api/v1/tasks/task-after-cancel/events')) return openSse();
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await submitImageCaptioning(container);
    const stop = await waitFor(() => {
      const button = container.querySelector<HTMLButtonElement>('button.stop-task-button');
      expect(button?.disabled).toBe(false);
      return button!;
    });
    fireEvent.click(stop);
    await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => urlOf(url).endsWith('/tasks/task-cancel-late/cancel'))).toBe(true));
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    selectModule(container, 'image_captioning');
    const editor = screen.getByRole<HTMLTextAreaElement>('textbox', { name: '遥感任务描述' });
    fireEvent.change(editor, { target: { value: 'new instruction' } });
    upload(container, [new File(['new scene'], 'new-scene.png', { type: 'image/png' })]);
    fireEvent.click(container.querySelector<HTMLButtonElement>('button.send-task-button')!);
    await waitFor(() => expect(document.querySelector('.hero-card p')?.textContent).toBe('new instruction'));

    await act(async () => {
      releaseCancellation(response({ ...snapshot('task-cancel-late', 'cancel_requested'), cancel_requested: true }));
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
    expect(screen.getAllByText('new instruction')).toHaveLength(1);
    expect(screen.queryByText('已向后端提交停止请求，Worker 会在安全边界结束。')).toBeNull();
    expect(screen.queryByText('task-cancel-late')).toBeNull();
  });

  it('ignores a late snapshot from the previous task after starting a new task', async () => {
    let executionCount = 0;
    let releaseOldSnapshot!: (value: Response) => void;
    const oldSnapshot = new Promise<Response>((resolve) => { releaseOldSnapshot = resolve; });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) {
        executionCount += 1;
        return response(accepted(executionCount === 1 ? 'task-old' : 'task-new'), 202);
      }
      if (url.endsWith('/api/v1/tasks/task-old')) return oldSnapshot;
      if (url.endsWith('/api/v1/tasks/task-new')) return response({ ...snapshot('task-new', 'running'), content: 'new task' });
      if (url.endsWith('/api/v1/tasks/task-new/events')) return openSse();
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await submitImageCaptioning(container);
    await waitFor(() => expect(container.querySelector('button.stop-task-button')).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    await submitImageCaptioning(container);
    await waitFor(() => expect(document.querySelector('.hero-task-id')?.textContent).toBe('task-new'));

    releaseOldSnapshot(response({ ...snapshot('task-old'), content: 'old task' }));
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(screen.queryByText('old task')).toBeNull();
    expect(document.querySelector('.hero-task-id')?.textContent).toBe('task-new');
  });

  it('shows honest creation feedback and ignores a late acceptance after starting over', async () => {
    let releaseAcceptance!: (value: Response) => void;
    const acceptance = new Promise<Response>((resolve) => { releaseAcceptance = resolve; });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = urlOf(input);
      if (url.endsWith('/api/v1/sessions/current')) return response(session);
      if (url.endsWith('/api/v1/conversations') && methodOf(init) === 'GET') return response({ items: [conversation], next_cursor: null, has_more: false });
      if (url.endsWith('/api/v1/modules')) return response(enabledImageCaptioningCatalog);
      if (url.endsWith('/api/v1/assets')) return response({ asset_id: 'asset-1', preview_url: '/api/v1/assets/asset-1/preview' }, 201);
      if (url.includes('/executions')) return acceptance;
      throw new Error(`unexpected request ${url}`);
    });
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(<App />);
    await submitImageCaptioning(container);
    await expect(screen.findByText('正在创建任务、上传并提交')).resolves.toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    expect(screen.getByRole<HTMLTextAreaElement>('textbox', { name: '遥感任务描述' }).value).toBe('');

    releaseAcceptance(response(accepted('task-too-late'), 202));
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(screen.queryByText('task-too-late')).toBeNull();
    expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
    expect(window.location.pathname).toBe('/');
  });
});
