import { fireEvent, render, screen, waitFor } from '@testing-library/react';
// @ts-expect-error Vitest provides Node built-ins at runtime; the browser app intentionally omits Node types.
import { readFileSync } from 'node:fs';
import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';
import type { TaskSnapshot } from '../lib/api';
import { HomeArtboard } from './HomeArtboard';

const appStyles = readFileSync('src/App.css', 'utf8');

const image = (name: string) => new File(['image'], name, { type: 'image/png' });
const accepted = { taskId: 'task-1', assetPreviews: ['/api/v1/assets/asset-1/preview', null] as [string | null, string | null] };

const taskSnapshot = (overrides: Partial<TaskSnapshot> = {}): TaskSnapshot => ({
  task_id: 'task-live', conversation_id: 'cnv-live', content: '分析港区影像', assets: [{ asset_id: 'asset-live', role: 'image' }],
  state: 'running', stage: 'step_running', cancel_requested: false, created_at: 'now', updated_at: 'now', result: null,
  source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
  ...overrides,
});

function upload(container: HTMLElement, files: File[]) {
  fireEvent.change(container.querySelector<HTMLInputElement>('input[type="file"]')!, { target: { files } });
}

function selectModule(container: HTMLElement, moduleName: string) {
  fireEvent.change(container.querySelector<HTMLSelectElement>('select[name="module"]')!, { target: { value: moduleName } });
}

function taskText(container: HTMLElement, value: string) {
  fireEvent.change(container.querySelector<HTMLTextAreaElement>('textarea')!, { target: { value } });
}

function submit(container: HTMLElement) {
  fireEvent.click(container.querySelector<HTMLButtonElement>('button.send-task-button')!);
}

describe('HomeArtboard module task construction', () => {
  it('renders the connection label supplied by the application state', () => {
    render(<HomeArtboard onSubmitTask={vi.fn()} connectionLabel="Worker 未就绪" />);

    expect(screen.getByText('Worker 未就绪')).toBeTruthy();
    expect(screen.queryByText('服务已连接')).toBeNull();
  });

  it('lists all eight supported modules in the evidence note', () => {
    render(<HomeArtboard onSubmitTask={vi.fn()} />);

    expect(screen.getByText('支持：变化检测 · 变化描述 · 影像描述 · 视觉问答 · 视觉定位 · 目标计数 · 场景分类 · 语义分割')).toBeTruthy();
  });

  it('opens in automatic routing and appends a second automatic upload without changing the display to explicit temporal mode', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} />);
    const first = image('first.png');
    const second = image('second.png');

    expect(container.querySelector<HTMLSelectElement>('select[name="module"]')?.value).toBe('auto');
    upload(container, [first]);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);

    upload(container, [second]);
    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(screen.getByText('first.png')).toBeTruthy();
    expect(screen.getByText('second.png')).toBeTruthy();
    expect(container.textContent).not.toContain('双时相输入影像');
  });

  it('uses the configured API origin for uploaded asset previews while editing', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue({
      taskId: 'task-cross-origin',
      assetPreviews: ['/api/v1/assets/asset-cross-origin/preview', null] as [string | null, string | null],
    });
    const { container } = render(<HomeArtboard
      apiBaseUrl="http://127.0.0.1:8000"
      onSubmitTask={onSubmitTask}
    />);
    fireEvent.click(screen.getByRole('button', { name: '选择影像描述模块' }));
    taskText(container, '描述这张影像');
    upload(container, [image('scene.png')]);
    submit(container);

    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(
      container.querySelector('.evidence-source-image')?.getAttribute('src'),
    ).toBe('http://127.0.0.1:8000/api/v1/assets/asset-cross-origin/preview'));
  });

  it('submits a ready task when Enter is pressed in the task description', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);
    selectModule(container, 'image_captioning');
    upload(container, [image('scene.png')]);
    taskText(container, '描述这张影像');

    fireEvent.keyDown(container.querySelector<HTMLTextAreaElement>('textarea')!, { key: 'Enter', code: 'Enter' });

    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledTimes(1));
  });

  it('keeps Shift+Enter available for a line break in the task description', () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);
    selectModule(container, 'image_captioning');
    upload(container, [image('scene.png')]);
    taskText(container, '第一行');

    fireEvent.keyDown(container.querySelector<HTMLTextAreaElement>('textarea')!, { key: 'Enter', code: 'Enter', shiftKey: true });

    expect(onSubmitTask).not.toHaveBeenCalled();
  });

  it('uses the active module, instruction and evidence as the task hero summary', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue({ ...accepted, taskId: 'task-caption' });
    const { container, rerender } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);
    fireEvent.click(screen.getByRole('button', { name: '选择影像描述模块' }));
    taskText(container, '描述篮球场与周边车辆');
    upload(container, [image('court.png')]);
    submit(container);
    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledTimes(1));

    rerender(<HomeArtboard
      onSubmitTask={onSubmitTask}
      taskActive
      taskSnapshot={taskSnapshot({
        task_id: 'task-caption',
        requested_module: 'image_captioning',
        content: 'module:image_captioning',
        assets: [{ asset_id: 'asset-court', role: 'image' }],
      })}
    />);

    const hero = container.querySelector('.hero-card')!;
    expect(hero.querySelector('h1')?.textContent).toBe('image_captioning');
    expect(hero.querySelector('p')?.textContent).toBe('描述篮球场与周边车辆');
    expect(hero.querySelector('.hero-task-assets')?.textContent).toBe('image: 未命名影像');
    expect(hero.querySelector('.hero-task-id')?.textContent).toBe('task-caption');

    rerender(<HomeArtboard onSubmitTask={onSubmitTask} taskActive taskSnapshot={taskSnapshot({
      task_id: 'task-history',
      requested_module: null,
      source: 'message',
      content: '比较两张历史影像的变化',
      assets: [{ asset_id: 'asset-before', role: 'image_t1' }, { asset_id: 'asset-after', role: 'image_t2' }],
    })} />);

    expect(hero.querySelector('h1')?.textContent).toBe('auto_route');
    expect(hero.querySelector('p')?.textContent).toBe('比较两张历史影像的变化');

    rerender(<HomeArtboard onSubmitTask={onSubmitTask} taskActive taskSnapshot={taskSnapshot({
      task_id: 'task-named-history',
      requested_module: 'change_detection',
      assets: [
        { asset_id: 'asset-before', role: 'image_t1', original_filename: 'before.tif' },
        { asset_id: 'asset-after', role: 'image_t2', original_filename: 'after.tif' },
      ],
    })} />);

    expect(hero.querySelector('.hero-task-assets')?.textContent).toBe('image_t1: before.tif · image_t2: after.tif');
  });

  it('keeps the same evidence frame and only replaces the lower evidence card', () => {
    const { container, rerender } = render(<HomeArtboard onSubmitTask={vi.fn()} />);
    selectModule(container, 'image_captioning');
    upload(container, [image('court.png')]);

    const editPreviewClasses = container.querySelector('.evidence-preview')?.className;
    expect(screen.getByText('证据优先')).toBeTruthy();

    rerender(<HomeArtboard onSubmitTask={vi.fn()} taskActive taskSnapshot={taskSnapshot({
      requested_module: 'image_captioning',
      assets: [{ asset_id: 'asset-court', role: 'image' }],
    })} />);

    expect(container.querySelector('.task-evidence-content .evidence-preview')?.className).toBe(editPreviewClasses);
    expect(container.querySelector('.temporal-evidence')).toBeNull();
    expect(container.querySelector('.task-evidence-content .evidence-card.execution-info')).toBeTruthy();
    expect(container.querySelector('.execution-info .evidence-card-art')).toBeTruthy();
    expect(screen.queryByText('证据优先')).toBeNull();
    expect(screen.getByRole('heading', { name: '执行信息' })).toBeTruthy();
    expect(appStyles).toMatch(/\.task-evidence-content\s*\{[^}]*display:\s*contents[^}]*\}/);
    expect(appStyles).not.toMatch(/\.task-evidence-content\s+\.evidence-preview\s*\{[^}]*height:/);
  });

  it.each([
    ['edit', false, null],
    ['creating', true, null],
    ['running', true, taskSnapshot()],
    ['completed', true, taskSnapshot({
      state: 'completed', stage: 'completed',
      result: { response: '任务完成', results: [{
        module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区与货轮相邻。' }, artifacts: [],
      }] },
    })],
  ])('keeps one stable dashboard shell in %s state', (state, taskActive, snapshot) => {
    const { container } = render(<HomeArtboard
      onSubmitTask={vi.fn()}
      taskActive={taskActive}
      taskSnapshot={snapshot}
      taskFeedback={null}
    />);

    expect(container.querySelector('.dashboard-header')).toBeTruthy();
    expect(screen.getByLabelText('任务导航')).toBeTruthy();
    expect(screen.getByRole('img', { name: '卫星观测地球' })).toBeTruthy();
    expect(screen.getByRole('complementary', { name: '影像与证据' })).toBeTruthy();
    expect(screen.getByRole('heading', { name: '影像与证据' })).toBeTruthy();
    expect(container.querySelectorAll('.hero-card')).toHaveLength(1);
    expect(container.querySelector('.home-main-column')).toBeTruthy();
    expect(container.querySelector('.home-workspace-slot')?.getAttribute('data-mode')).toBe(taskActive ? 'task' : 'edit');
    const workspaceSlot = container.querySelector('.home-workspace-slot');
    const evidenceSlot = container.querySelector('.evidence-content-slot');
    expect(evidenceSlot).toBeTruthy();
    expect(evidenceSlot?.getAttribute('tabindex')).toBe('0');
    expect(evidenceSlot?.getAttribute('data-testid')).toBe('evidence-content-scroll');
    expect(evidenceSlot?.getAttribute('aria-label')).toBe('影像与证据内容');
    if (taskActive) {
      expect(workspaceSlot?.getAttribute('tabindex')).toBe('0');
      expect(workspaceSlot?.getAttribute('data-testid')).toBe('home-workspace-scroll');
      expect(workspaceSlot?.getAttribute('aria-label')).toBe('任务内容');
    } else {
      expect(workspaceSlot?.getAttribute('tabindex')).toBeNull();
    }
    expect(container.querySelector('.task-evidence-column')).toBeNull();
    expect(container.textContent).not.toMatch(/并排对比|叠加视图|结果图层/);

    if (state === 'edit') {
      expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
      expect(screen.getByText('证据优先')).toBeTruthy();
    } else if (state === 'creating') {
      expect(screen.getByText('任务尚未取得服务端快照')).toBeTruthy();
      expect(screen.getByText('证据优先')).toBeTruthy();
    } else if (state === 'running') {
      expect(screen.getByText('模型正在分析影像')).toBeTruthy();
      expect(screen.getByRole('heading', { name: '执行信息' })).toBeTruthy();
    } else {
      expect(screen.getByText('港区与货轮相邻。')).toBeTruthy();
      expect(screen.getByRole('heading', { name: '执行信息' })).toBeTruthy();
    }
  });

  it('keeps the edit mission sized while fitting the composer without internal scrolling', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} />);
    const workspace = container.querySelector('.home-workspace-slot[data-mode="edit"]');
    const composer = workspace?.querySelector(':scope > .task-composer-panel');

    expect(workspace?.querySelector(':scope > .mission-panel')).toBeTruthy();
    expect(composer).toBeTruthy();
    expect(composer?.getAttribute('tabindex')).toBeNull();
    expect(composer?.getAttribute('data-testid')).toBeNull();
    const editSlotRule = appStyles.match(/\.home-workspace-slot\[data-mode='edit'\]\s*\{([^}]*)\}/)?.[1] ?? '';
    expect(editSlotRule).toMatch(/display:\s*flex/);
    expect(editSlotRule).toMatch(/flex-direction:\s*column/);
    expect(editSlotRule).toMatch(/gap:\s*18px/);
    expect(editSlotRule).toMatch(/min-height:\s*0/);
    expect(editSlotRule).toMatch(/overflow:\s*hidden/);
    expect(appStyles).toMatch(/\.home-workspace-slot\[data-mode='edit'\]\s*>\s*\.mission-panel\s*\{[^}]*min-height:\s*0[^}]*flex:\s*1\s+1\s+auto[^}]*\}/);
    expect(appStyles).toMatch(/\.home-workspace-slot\[data-mode='edit'\]\s*>\s*\.task-composer-panel\s*\{[^}]*flex:\s*0\s+0\s+auto[^}]*\}/);
    const composerRule = appStyles.match(/\.task-composer-panel\s*\{([^}]*)\}/)?.[1] ?? '';
    expect(composerRule).toMatch(/overflow:\s*hidden/);
    expect(composerRule).not.toMatch(/overflow-y:\s*auto/);
    expect(appStyles).toMatch(/\.home-dashboard \.task-composer-panel\s*\{[^}]*height:\s*204px[^}]*padding:\s*14px\s+30px\s+12px[^}]*\}/);
    expect(appStyles).toMatch(/data-home-layout='wide'[^}]*\.task-composer-panel\s*\{[^}]*height:\s*clamp\(172px,\s*18\.889dvh,\s*204px\)[^}]*padding:\s*10px\s+30px\s+8px[^}]*\}/);
    expect(appStyles).toMatch(/\.home-dashboard \.composer-tool, \.home-dashboard \.send-task-button\s*\{[^}]*height:\s*52px[^}]*\}/);
    expect(appStyles).toMatch(/\.home-dashboard \.composer-hint, \.home-dashboard \.composer-feedback\s*\{[^}]*margin-top:\s*14px[^}]*\}/);
    expect(appStyles).not.toMatch(/data-home-layout='wide'[^}]*\.composer-tool, [^}]*\.send-task-button\s*\{[^}]*height:\s*38px[^}]*\}/);
    expect(appStyles).toMatch(/\.home-workspace-slot\[data-mode='task'\]\s*\{[^}]*overflow-y:\s*auto[^}]*\}/);
    expect(appStyles).toMatch(/data-home-layout='stacked'[^}]*\.mission-panel\s*\{[^}]*min-height:\s*880px[^}]*flex-basis:\s*880px[^}]*\}/);
    expect(appStyles).toMatch(/data-home-layout='stacked'[^}]*\.task-composer-panel\s*\{[^}]*height:\s*auto[^}]*min-height:\s*220px[^}]*\}/);
    expect(appStyles).toMatch(/data-home-layout='stacked'[^}]*\.home-workspace-slot\[data-mode='edit'\]\s*\{[^}]*flex:\s*0\s+0\s+auto[^}]*overflow:\s*visible[^}]*\}/);
  });

  it('keeps every automatic module result and the new-analysis action in the workspace scroll slot', () => {
    const { container } = render(<HomeArtboard
      onSubmitTask={vi.fn()}
      taskActive
      taskSnapshot={taskSnapshot({
        state: 'completed', stage: 'completed', requested_module: null,
        result: { response: '任务完成', results: [
          { module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] },
          { module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '可见货轮' }, artifacts: [] },
        ] },
      })}
    />);

    const workspace = container.querySelector('.home-workspace-slot')!;
    const resultList = workspace.querySelector('.task-main-content > .result-workbench-list');
    expect(resultList).toBeTruthy();
    expect(resultList?.querySelectorAll('[aria-label^="模块结果："]')).toHaveLength(2);
    expect(resultList?.querySelector('button')?.textContent).toBe('重新分析');
  });

  it('uses hidden-scrollbar slots without adding a second task evidence background', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} taskActive taskSnapshot={taskSnapshot()} />);

    expect(container.querySelector('.evidence-content-slot > .task-evidence-content')).toBeTruthy();
    expect(container.querySelector('.evidence-content-slot .evidence-card.execution-info')).toBeTruthy();
    expect(container.querySelectorAll('.evidence-column > .right-background')).toHaveLength(1);

    for (const declarations of [
      appStyles.match(/\.home-workspace-slot\[data-mode='task'\]\s*\{([^}]*)\}/)?.[1] ?? '',
      appStyles.match(/\.evidence-content-slot\s*\{([^}]*)\}/)?.[1] ?? '',
    ]) {
      expect(declarations).toMatch(/min-height:\s*0/);
      expect(declarations).toMatch(/overflow-x:\s*hidden/);
      expect(declarations).toMatch(/overflow-y:\s*auto/);
      expect(declarations).toMatch(/scrollbar-width:\s*none/);
    }
    expect(appStyles).toMatch(/\.home-workspace-slot\[data-mode='task'\]::?-webkit-scrollbar\s*\{[^}]*display:\s*none[^}]*\}/);
    expect(appStyles).toMatch(/\.evidence-content-slot::?-webkit-scrollbar\s*\{[^}]*display:\s*none[^}]*\}/);
    expect(appStyles).toMatch(/\.task-evidence-content\s*\{[^}]*display:\s*contents[^}]*\}/);
  });

  it('blocks a disabled explicit module in both the button and submit handler', () => {
    const onSubmitTask = vi.fn();
    const { container } = render(<HomeArtboard
      onSubmitTask={onSubmitTask}
      moduleCatalogStatus="ready"
      moduleCatalog={[{ name: 'image_captioning', display_name: '影像描述', enabled: false, runtime_state: 'offline' }]}
    />);
    selectModule(container, 'image_captioning');
    upload(container, [image('scene.png')]);
    taskText(container, 'describe image');

    expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('status').textContent).toContain('影像描述模块已禁用');
    fireEvent.submit(container.querySelector('form')!);

    expect(onSubmitTask).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toContain('影像描述模块已禁用');
  });

  it('allows an enabled lazily unloaded module to submit normally', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard
      onSubmitTask={onSubmitTask}
      moduleCatalogStatus="ready"
      moduleCatalog={[{ name: 'image_captioning', enabled: true, runtime_state: 'unloaded' }]}
    />);
    selectModule(container, 'image_captioning');
    upload(container, [image('scene.png')]);
    taskText(container, 'describe image');

    expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(false);
    submit(container);

    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledTimes(1));
  });

  it('keeps automatic routing available during a catalog error but blocks it when every catalog module is disabled', () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container, rerender } = render(<HomeArtboard onSubmitTask={onSubmitTask} moduleCatalogStatus="error" moduleCatalog={[]} />);
    selectModule(container, 'auto');
    upload(container, [image('scene.png')]);
    taskText(container, 'describe visible land cover');
    expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(false);

    rerender(<HomeArtboard
      onSubmitTask={onSubmitTask}
      moduleCatalogStatus="ready"
      moduleCatalog={[{ name: 'visual_qa', enabled: false, runtime_state: 'unloaded' }]}
    />);

    expect(screen.getByRole('button', { name: '发送任务' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('status').textContent).toContain('当前没有可用模块');
  });

  it('keeps local evidence visible and zoomable while task creation awaits its first snapshot', () => {
    const { container, rerender } = render(<HomeArtboard onSubmitTask={vi.fn()} />);
    selectModule(container, 'image_captioning');
    upload(container, [image('pending-scene.png')]);

    rerender(<HomeArtboard onSubmitTask={vi.fn()} taskActive taskSnapshot={null} />);

    expect(screen.getByText('任务尚未取得服务端快照')).toBeTruthy();
    const preview = screen.getByRole('img', { name: '输入影像输入影像' });
    expect(screen.getByText('pending-scene.png')).toBeTruthy();
    fireEvent.load(preview);
    expect(screen.getByRole('button', { name: '放大输入影像' })).toBeTruthy();
  });

  it('reports local evidence selection, removal, and reset to its owner', () => {
    const onLocalEvidenceChange = vi.fn();
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} onLocalEvidenceChange={onLocalEvidenceChange} />);
    const local = image('pending-scene.png');

    upload(container, [local]);
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([local, null]);

    fireEvent.click(screen.getByRole('button', { name: '移除输入影像' }));
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([null, null]);

    upload(container, [local]);
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([null, null]);
  });

  it('keeps the provided resource bay in the shared header in edit and task states', () => {
    const { rerender } = render(<HomeArtboard onSubmitTask={vi.fn()} resourceBay={<p>共享资源舱内容</p>} />);
    fireEvent.click(screen.getByRole('button', { name: '资源舱' }));
    expect(screen.getByText('共享资源舱内容')).toBeTruthy();

    rerender(<HomeArtboard onSubmitTask={vi.fn()} taskActive resourceBay={<p>共享资源舱内容</p>} />);
    expect(screen.getByText('共享资源舱内容')).toBeTruthy();
    expect(screen.getByLabelText('任务导航')).toBeTruthy();
  });

  it('connects shared recent tasks and view-all history requests to dashboard chrome', () => {
    const onRecentTaskSelect = vi.fn();
    const onViewAllHistory = vi.fn();
    render(<HomeArtboard
      onSubmitTask={vi.fn()}
      recentTasks={[{ taskId: 'task-live', title: '真实最近任务', state: 'completed', updatedAt: '2026-08-13T08:04:00Z' }]}
      recentTasksStatus="ready"
      onRecentTaskSelect={onRecentTaskSelect}
      onViewAllHistory={onViewAllHistory}
    />);

    fireEvent.click(screen.getByRole('button', { name: /真实最近任务/ }));
    expect(onRecentTaskSelect).toHaveBeenCalledWith('task-live');
    fireEvent.click(screen.getByRole('button', { name: /查看全部对话/ }));
    expect(onViewAllHistory).toHaveBeenCalledTimes(1);
  });

  it('links every sidebar module shortcut to the existing module form defaults', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} />);

    fireEvent.click(screen.getByRole('button', { name: '选择场景分类模块' }));

    expect(container.querySelector<HTMLSelectElement>('select[name="module"]')?.value).toBe('scene_classification');
    expect(container.querySelector<HTMLInputElement>('input[name="top_k"]')?.value).toBe('1');
    expect(container.querySelector<HTMLInputElement>('input[type="file"]')?.multiple).toBe(false);
  });

  it('starts a fresh preselected edit flow when a task shortcut is clicked from task mode', () => {
    const onNewTask = vi.fn();
    function ControlledHome() {
      const [taskActive, setTaskActive] = useState(true);
      return <HomeArtboard
        onSubmitTask={vi.fn()}
        taskActive={taskActive}
        taskSnapshot={null}
        taskFeedback={null}
        onNewTask={() => { onNewTask(); setTaskActive(false); }}
      />;
    }
    const { container } = render(<ControlledHome />);

    fireEvent.click(screen.getByRole('button', { name: '选择目标计数模块' }));

    expect(onNewTask).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
    expect(container.querySelector<HTMLSelectElement>('select[name="module"]')?.value).toBe('object_counting');
  });

  it.each([
    ['scene_classification', '选择场景分类模块'],
    ['change_detection', '选择变化检测模块'],
  ])('does not restore stale evidence when leaving task mode through the %s shortcut', (moduleName, shortcutLabel) => {
    const onLocalEvidenceChange = vi.fn();
    function ControlledHome() {
      const [taskActive, setTaskActive] = useState(false);
      return <>
        <button type="button" onClick={() => setTaskActive(true)}>进入任务态</button>
        <HomeArtboard
          onSubmitTask={vi.fn()}
          taskActive={taskActive}
          taskSnapshot={null}
          taskFeedback={null}
          onNewTask={() => setTaskActive(false)}
          onLocalEvidenceChange={onLocalEvidenceChange}
        />
      </>;
    }
    const { container } = render(<ControlledHome />);

    selectModule(container, 'auto');
    upload(container, [image('first.png'), image('second.png')]);
    onLocalEvidenceChange.mockClear();
    fireEvent.click(screen.getByRole('button', { name: '进入任务态' }));
    fireEvent.click(screen.getByRole('button', { name: shortcutLabel }));

    expect(container.querySelector<HTMLSelectElement>('select[name="module"]')?.value).toBe(moduleName);
    expect(container.querySelector('.evidence-source-image')).toBeNull();
    expect(onLocalEvidenceChange).toHaveBeenCalledTimes(1);
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([null, null]);
  });

  it('preserves the existing edit-mode evidence policy when changing modules', () => {
    const onLocalEvidenceChange = vi.fn();
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} onLocalEvidenceChange={onLocalEvidenceChange} />);
    const first = image('first.png');
    const second = image('second.png');

    selectModule(container, 'auto');
    upload(container, [first, second]);
    selectModule(container, 'change_detection');
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([first, second]);

    selectModule(container, 'scene_classification');
    expect(onLocalEvidenceChange).toHaveBeenLastCalledWith([first, null]);
  });

  it('resets files and errors when a new remote-sensing task is started', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} />);
    selectModule(container, 'object_counting');
    upload(container, [image('scene.png')]);
    taskText(container, 'count objects');
    submit(container);
    expect(screen.getByRole('alert')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));

    expect(container.querySelector<HTMLSelectElement>('select[name="module"]')?.value).toBe('auto');
    expect(container.querySelector<HTMLTextAreaElement>('textarea')?.value).toBe('');
    expect(container.querySelector('.evidence-source-image')).toBeNull();
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('returns a terminal task to the editor through the shared new-task handler', () => {
    const onNewTask = vi.fn();
    function ControlledHome() {
      const [taskActive, setTaskActive] = useState(true);
      return <HomeArtboard
        onSubmitTask={vi.fn()}
        taskActive={taskActive}
        taskSnapshot={{
          task_id: 'failed-task', conversation_id: 'cnv', content: 'failed input', assets: [], state: 'failed', stage: 'failed',
          cancel_requested: false, created_at: 'now', updated_at: 'now', result: null, source: 'module', requested_module: 'image_captioning',
          parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
        }}
        taskFeedback={null}
        onNewTask={() => { onNewTask(); setTaskActive(false); }}
      />;
    }
    render(<ControlledHome />);

    fireEvent.click(screen.getByRole('button', { name: '重新分析' }));

    expect(onNewTask).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('textbox', { name: '遥感任务描述' })).toBeTruthy();
  });

  it('shows eight explicit modules and presets the count shortcut to object_counting', () => {
    const { container } = render(<HomeArtboard onSubmitTask={vi.fn()} />);

    const moduleSelect = container.querySelector<HTMLSelectElement>('select[name="module"]')!;
    expect([...moduleSelect.options].filter((option) => option.value !== 'auto')).toHaveLength(8);

    fireEvent.click(container.querySelectorAll<HTMLButtonElement>('.capability-card')[2]);
    expect(moduleSelect.value).toBe('object_counting');
  });

  it('renders module-contract fields and blocks an explicit module with a missing required parameter', () => {
    const onSubmitTask = vi.fn();
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);

    selectModule(container, 'object_counting');
    expect(container.querySelector('[name="object_type"]')).toBeTruthy();
    upload(container, [image('count.png')]);
    taskText(container, 'count airplanes');
    submit(container);

    expect(onSubmitTask).not.toHaveBeenCalled();
    expect(screen.getByRole('alert').textContent).toContain('目标类型');
  });

  it('enforces two ordered images for an explicit temporal module before submitting its parameter values', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);

    selectModule(container, 'change_detection');
    upload(container, [image('before.png')]);
    taskText(container, 'detect changes');
    submit(container);
    expect(onSubmitTask).not.toHaveBeenCalled();

    upload(container, [image('after.png')]);
    submit(container);
    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledWith(expect.objectContaining({
      moduleName: 'change_detection',
      content: 'detect changes',
      parameterValues: { confidence_threshold: 0.5 },
    })));
    const request = onSubmitTask.mock.calls[0][0];
    expect(request.slots[0]?.name).toBe('before.png');
    expect(request.slots[1]?.name).toBe('after.png');
  });

  it('keeps automatic routing as a natural-language submission with one or two images and no explicit parameters', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);

    selectModule(container, 'auto');
    expect(container.querySelector('.module-parameter-fields')).toBeNull();
    upload(container, [image('scene.png')]);
    taskText(container, 'describe the visible land cover');
    submit(container);

    await waitFor(() => expect(onSubmitTask).toHaveBeenCalledWith(expect.objectContaining({
      moduleName: 'auto',
      content: 'describe the visible land cover',
      parameterValues: {},
    })));
    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview')?.textContent).toContain('输入影像');
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('shows two controlled generic evidence frames after an automatic two-image submission without a temporal claim', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue({
      taskId: 'task-two',
      assetPreviews: ['/api/v1/assets/asset-1/preview', '/api/v1/assets/asset-2/preview'],
    });
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);

    selectModule(container, 'auto');
    upload(container, [image('first.png'), image('second.png')]);
    taskText(container, 'compare these inputs');
    submit(container);

    await waitFor(() => expect(container.querySelectorAll('.evidence-source-image')[1]?.getAttribute('src')).toBe('/api/v1/assets/asset-2/preview'));
    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('replaces the local preview with the returned authorized asset preview URL after submission', async () => {
    const onSubmitTask = vi.fn().mockResolvedValue(accepted);
    const { container } = render(<HomeArtboard onSubmitTask={onSubmitTask} />);

    selectModule(container, 'image_captioning');
    upload(container, [image('scene.png')]);
    taskText(container, 'describe image');
    submit(container);

    await waitFor(() => expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).toBe('/api/v1/assets/asset-1/preview'));
  });
});
