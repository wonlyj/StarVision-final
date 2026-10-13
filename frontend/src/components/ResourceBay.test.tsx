import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { moduleRuntimePresentation, ResourceBay } from './ResourceBay';

const modules = [
  { name: 'image_captioning', display_name: '影像描述', enabled: true, runtime_state: 'ready' },
  { name: 'visual_qa', display_name: '视觉问答', enabled: false, runtime_state: 'offline' },
];

describe('ResourceBay', () => {
  it.each([
    [{ name: 'lazy_module', enabled: true, runtime_state: 'unloaded' }, '按需就绪', 'available'],
    [{ name: 'loaded_module', enabled: true, runtime_state: 'ready' }, '已加载', 'ready'],
    [{ name: 'running_module', enabled: true, runtime_state: 'busy' }, '推理中', 'busy'],
    [{ name: 'offline_module', enabled: false, runtime_state: 'ready' }, '不可用', 'disabled'],
    [{ name: 'unknown_module', enabled: true, runtime_state: 'unexpected' }, '状态未知', 'unknown'],
    [{ name: 'missing_state_module', enabled: true }, '状态未知', 'unknown'],
  ] as const)('presents runtime state %# in Chinese without exposing the API token', (module, label, tone) => {
    expect(moduleRuntimePresentation(module)).toEqual({ label, tone });
    render(<ResourceBay modules={[module]} evidence={[]} history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);

    expect(screen.getByText(label)).toBeTruthy();
    if ('runtime_state' in module) expect(screen.queryByText(module.runtime_state)).toBeNull();
    expect(screen.getByText(label).classList.contains('resource-state')).toBe(true);
    expect(screen.getByText(label).classList.contains(`resource-state--${tone}`)).toBe(true);
  });

  it('renders live module capability fields and an explicit empty evidence state', () => {
    render(<ResourceBay modules={modules} evidence={[]} history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);

    expect(screen.getByText('image_captioning')).toBeTruthy();
    expect(screen.getByText('已加载')).toBeTruthy();
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getByText('当前没有可展示的影像证据。')).toBeTruthy();
  });

  it('presents shared history and dispatches the selected task without loading its own data', () => {
    const onSelectTask = vi.fn();
    render(<ResourceBay modules={modules} evidence={[]} history={[
      { taskId: 'task-2', title: '港区变化', state: 'completed', updatedAt: '2026-08-12T10:00:00Z' },
    ]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={onSelectTask} />);

    const historyTab = screen.getByRole('tab', { name: '历史任务' });
    fireEvent.click(historyTab);
    expect(screen.getByText('港区变化')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /港区变化/ }));
    expect(onSelectTask).toHaveBeenCalledWith('task-2');
  });

  it('shows shared history loading, empty, and error states and retries on demand', () => {
    const onRetryHistory = vi.fn();
    const { rerender } = render(<ResourceBay modules={modules} evidence={[]} history={[]} historyStatus="loading" onRetryHistory={onRetryHistory} onSelectTask={vi.fn()} />);

    fireEvent.click(screen.getByRole('tab', { name: '历史任务' }));
    expect(screen.getByRole('status').textContent).toContain('正在读取');
    rerender(<ResourceBay modules={modules} evidence={[]} history={[]} historyStatus="error" onRetryHistory={onRetryHistory} onSelectTask={vi.fn()} requestedTab={{ tab: 'history', revision: 1 }} />);
    expect(screen.getByRole('alert').textContent).toContain('历史任务加载失败');
    fireEvent.click(screen.getByRole('button', { name: '重试' }));
    expect(onRetryHistory).toHaveBeenCalledTimes(1);
    rerender(<ResourceBay modules={modules} evidence={[]} history={[]} historyStatus="ready" onRetryHistory={onRetryHistory} onSelectTask={vi.fn()} requestedTab={{ tab: 'history', revision: 1 }} />);
    expect(screen.getByText('暂无后端历史任务。')).toBeTruthy();
  });

  it('switches to history when a newer external tab request arrives', () => {
    const history = [{ taskId: 'task-2', title: '外部请求历史', state: 'completed' as const, updatedAt: '2026-08-12T10:00:00Z' }];
    const { rerender } = render(<ResourceBay modules={modules} evidence={[]} history={history} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);

    expect(screen.queryByText('外部请求历史')).toBeNull();
    rerender(<ResourceBay modules={modules} evidence={[]} history={history} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} requestedTab={{ tab: 'history', revision: 1 }} />);

    expect(screen.getByText('外部请求历史')).toBeTruthy();
    expect(screen.getByRole('tab', { name: '历史任务' }).getAttribute('aria-selected')).toBe('true');
  });

  it('retries the module catalog independently and renders its live result', async () => {
    const onRetryModules = vi.fn();
    const { rerender } = render(<ResourceBay modules={[]} evidence={[]} modulesLoading={false} modulesError="模块目录离线" onRetryModules={onRetryModules} history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);

    expect(screen.getByRole('alert').textContent).toContain('模块目录离线');
    fireEvent.click(screen.getByRole('button', { name: '重试模块目录' }));
    expect(onRetryModules).toHaveBeenCalledTimes(1);

    rerender(<ResourceBay modules={modules} evidence={[]} modulesLoading={false} modulesError={null} onRetryModules={onRetryModules} history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);
    expect(screen.getByText('image_captioning')).toBeTruthy();
  });

  it('labels presentation-only local evidence without treating it as persisted', () => {
    render(<ResourceBay modules={[]} evidence={[{ assetId: 'local:0', role: 'image', previewUrl: 'blob:pending', filename: 'pending.png', persisted: false }]} history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));
    expect(screen.getByText('pending.png')).toBeTruthy();
    expect(screen.getByText('待上传')).toBeTruthy();
  });

  it('authenticates persisted evidence images in development Header mode', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, blob: vi.fn().mockResolvedValue(new Blob(['image'])) });
    class TestURL extends URL {
      static createObjectURL = vi.fn().mockReturnValue('blob:resource-evidence');
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('fetch', fetchMock);
    vi.stubGlobal('URL', TestURL);

    render(<ResourceBay modules={[]} evidence={[{ assetId: 'asset-1', role: 'image', previewUrl: 'http://api.test/api/v1/assets/asset-1/preview', persisted: true }]} developmentSessionId="development-session" apiBaseUrl="http://api.test" history={[]} historyStatus="ready" onRetryHistory={vi.fn()} onSelectTask={vi.fn()} />);
    fireEvent.click(screen.getByRole('tab', { name: '当前影像' }));

    await waitFor(() => expect(screen.getByRole('img').getAttribute('src')).toBe('blob:resource-evidence'));
    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/assets/asset-1/preview', expect.objectContaining({ headers: { 'X-Session-ID': 'development-session' } }));
    vi.unstubAllGlobals();
  });
});
