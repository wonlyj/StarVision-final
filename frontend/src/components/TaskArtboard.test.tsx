import { fireEvent, render, screen } from '@testing-library/react';
// @ts-expect-error Vitest provides Node built-ins at runtime; the browser app intentionally omits Node types.
import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import type { TaskSnapshot } from '../lib/api';
import { TaskEvidenceContent, TaskMainContent, taskStatusCopy } from './TaskArtboard';

const appStyles = readFileSync('src/App.css', 'utf8');

const snapshot = (overrides: Partial<TaskSnapshot> = {}): TaskSnapshot => ({
  task_id: 'task-live', conversation_id: 'cnv-live', content: '请描述港区影像', assets: [], state: 'running', stage: 'task_started',
  cancel_requested: false, created_at: 'now', updated_at: 'now', result: null, source: 'module', requested_module: 'image_captioning', parameters: {}, retry_of_task_id: null, retry_mode: 'failed_steps', plan: [],
  ...overrides,
});

describe('TaskArtboard', () => {
  it('does not repeat the instruction and module already shown in the task hero', () => {
    render(<TaskMainContent snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);

    expect(screen.queryByText('请描述港区影像')).toBeNull();
    expect(screen.queryByText('image_captioning')).toBeNull();
  });

  it('marks the analysis stage current when the backend reports step_started', () => {
    render(<TaskMainContent snapshot={snapshot({ state: 'running', stage: 'step_started' })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('接收任务').closest('li')?.getAttribute('data-status')).toBe('complete');
    expect(screen.getByText('校验影像与参数').closest('li')?.getAttribute('data-status')).toBe('complete');
    expect(screen.getByText('等待模型 Worker').closest('li')?.getAttribute('data-status')).toBe('complete');
    expect(screen.getByText('执行遥感分析').closest('li')?.getAttribute('data-status')).toBe('current');
    expect(screen.getByText('整理结果与证据').closest('li')?.getAttribute('data-status')).toBe('waiting');
  });

  it('shows result composition while a completed step awaits the terminal task snapshot', () => {
    render(<TaskMainContent snapshot={snapshot({ state: 'running', stage: 'step_completed' })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('正在整理结果')).toBeTruthy();
    expect(screen.getByText('整理结果与证据').closest('li')?.getAttribute('data-status')).toBe('current');
  });

  it('uses the current-step local artwork behind the live task status', () => {
    const { container } = render(<TaskMainContent snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelector('.execution-current-step > img')?.getAttribute('src')).toBe('/local-assets/current-step.png');
  });

  it('shows a server-controlled source preview while a persisted task is running', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      assets: [{ asset_id: 'asset-live', role: 'image' }],
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelector('.task-evidence-content .evidence-source-image')?.getAttribute('src'))
      .toBe('https://api.example/api/v1/assets/asset-live/preview');
  });

  it('uses original filenames when a completed task is restored after refresh', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed',
      assets: [
        { asset_id: 'asset-before', role: 'image_t1', original_filename: 'before.tif' },
        { asset_id: 'asset-after', role: 'image_t2', original_filename: 'after.tif' },
      ],
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('before.tif')).toBeTruthy();
    expect(screen.getByText('after.tif')).toBeTruthy();
    expect(screen.queryByRole('button', { name: '更换' })).toBeNull();
  });

  it('shows one generic evidence frame for an automatic one-image snapshot', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      requested_module: null,
      assets: [{ asset_id: 'asset-auto-one', role: 'image' }],
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('shows two numbered generic frames for an automatic two-image snapshot', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      requested_module: null,
      assets: [
        { asset_id: 'asset-auto-one', role: 'image' },
        { asset_id: 'asset-auto-two', role: 'image' },
      ],
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    const sources = container.querySelectorAll('.evidence-source-image');
    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(sources[0]?.getAttribute('src')).toBe('https://api.example/api/v1/assets/asset-auto-one/preview');
    expect(sources[1]?.getAttribute('src')).toBe('https://api.example/api/v1/assets/asset-auto-two/preview');
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('keeps an automatic snapshot generic even when its assets use temporal role names', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      requested_module: null,
      assets: [
        { asset_id: 'asset-auto-before', role: 'image_t1' },
        { asset_id: 'asset-auto-after', role: 'image_t2' },
      ],
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelectorAll('.evidence-source-image')).toHaveLength(2);
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('does not call two ordinary image assets temporal for an explicit single-image module', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      requested_module: 'image_captioning',
      assets: [
        { asset_id: 'asset-first', role: 'image' },
        { asset_id: 'asset-second', role: 'image' },
      ],
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview')?.textContent).not.toContain('双时相');
  });

  it('selects the requested module from a real nested ExecutionOutcome result', () => {
    const onNewTask = vi.fn();
    render(<TaskMainContent snapshot={snapshot({
      state: 'completed', stage: 'completed',
      result: {
        response: '任务完成', results: [
          { module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '不应显示' }, artifacts: [] },
          { module_name: 'image_captioning', status: 'success', summary: '影像描述完成', data: { caption: '港区与货轮相邻。' }, artifacts: [] },
        ],
      },
    })} onCancel={vi.fn()} onNewTask={onNewTask} feedback={null} />);

    expect(screen.getByText('港区与货轮相邻。')).toBeTruthy();
    expect(screen.getByLabelText('模块结果：image_captioning')).toBeTruthy();
    const actions = screen.getAllByRole('button', { name: '重新分析' });
    expect(actions).toHaveLength(1);
    fireEvent.click(actions[0]);
    expect(onNewTask).toHaveBeenCalledTimes(1);
    expect(screen.queryByText('正在执行任务')).toBeNull();
  });

  it('renders every standard module result for an automatic multi-step outcome', () => {
    render(<TaskMainContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      result: { response: '任务完成', results: [
        { module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] },
        { module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '可见货轮' }, artifacts: [] },
      ] },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('港区影像')).toBeTruthy();
    expect(screen.getByText('可见货轮')).toBeTruthy();
    expect(screen.getByLabelText('模块结果：image_captioning')).toBeTruthy();
    expect(screen.getByLabelText('模块结果：visual_qa')).toBeTruthy();
  });

  it('orders repeated module results by plan and labels each card with its sub-request', () => {
    render(<TaskMainContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      result: {
        response: '任务完成',
        plan: [
          { task_id: 'step-ask-roads', label: '道路是否被积水淹没？' },
          { task_id: 'step-ask-cars', label: '画面中有多少辆汽车？' },
        ],
        results: [
          { step_id: 'step-ask-cars', module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '12 辆汽车' }, artifacts: [] },
          { step_id: 'step-ask-roads', module_name: 'visual_qa', status: 'success', summary: '问答完成', data: { answer: '道路未被淹没' }, artifacts: [] },
        ],
      },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual([
      '道路是否被积水淹没？',
      '画面中有多少辆汽车？',
    ]);
    expect(screen.getAllByLabelText('模块结果：visual_qa')).toHaveLength(2);
  });

  it('falls back to the module title when a matched plan item has no label', () => {
    render(<TaskMainContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      result: {
        response: '任务完成',
        plan: [{ task_id: 'step-caption' }],
        results: [{ step_id: 'step-caption', module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] }],
      },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByRole('heading', { level: 2, name: '影像智能分析结果' })).toBeTruthy();
  });

  it('shows an explicit empty-result state when an outcome has no usable module result', () => {
    render(<TaskMainContent snapshot={snapshot({ state: 'completed', result: { response: '任务完成', results: [] } })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('没有可展示的模块结果。')).toBeTruthy();
  });

  it('shows a controlled backend failure message and offers a new analysis', () => {
    const onNewTask = vi.fn();
    render(<TaskMainContent snapshot={snapshot({
      state: 'failed',
      stage: 'failed',
      result: { error_code: 'MODEL_LOAD_FAILED', message: '模型加载失败，请检查权重。' },
    })} onCancel={vi.fn()} onNewTask={onNewTask} feedback={null} />);

    expect(screen.getByText('任务执行失败')).toBeTruthy();
    expect(screen.getByText('模型加载失败，请检查权重。')).toBeTruthy();
    expect(screen.queryByText('没有可展示的模块结果。')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: '重新分析' }));
    expect(onNewTask).toHaveBeenCalledTimes(1);
  });

  it('marks Fake Worker evidence as simulated instead of real', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed',
      result: { mock: true, response: '模拟完成', results: [] },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('模拟任务')).toBeTruthy();
    expect(screen.queryByText('真实任务')).toBeNull();
  });

  it('keeps mock false results neutral because it is not trusted execution provenance', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed',
      result: { mock: false, response: '完成', results: [] },
    })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('后端任务结果')).toBeTruthy();
    expect(screen.queryByText('真实任务')).toBeNull();
    expect(screen.queryByText('模拟任务')).toBeNull();
  });

  it('explains a cancelled task without presenting it as an empty result', () => {
    const onNewTask = vi.fn();
    render(<TaskMainContent snapshot={snapshot({ state: 'cancelled', stage: 'cancelled' })} onCancel={vi.fn()} onNewTask={onNewTask} feedback={null} />);

    expect(screen.getByText('任务已取消')).toBeTruthy();
    expect(screen.queryByText('没有可展示的模块结果。')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: '新建遥感任务' }));
    expect(onNewTask).toHaveBeenCalledTimes(1);
  });

  it('keeps a cancellation request in the live execution timeline until cancellation is terminal', () => {
    render(<TaskMainContent snapshot={snapshot({ state: 'cancel_requested', stage: 'step_started', cancel_requested: true })} onCancel={vi.fn()} onNewTask={vi.fn()} feedback={null} />);

    expect(screen.getByText('正在执行任务')).toBeTruthy();
    expect(screen.getByText('正在取消任务')).toBeTruthy();
    expect(screen.getByText('执行遥感分析').closest('li')?.getAttribute('data-status')).toBe('current');
    expect(screen.queryByRole('button', { name: '新建遥感任务' })).toBeNull();
    expect(screen.queryByRole('button', { name: '停止任务' })).toBeNull();
  });

  it('keeps completed temporal evidence source-only after a persisted task is restored', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed',
      requested_module: 'change_detection',
      assets: [
        { asset_id: 'asset-before', role: 'image_t1' },
        { asset_id: 'asset-after', role: 'image_t2' },
      ],
      result: {
        response: '任务完成',
        results: [{
          module_name: 'change_detection',
          status: 'success',
          summary: '变化完成',
          data: { annotations: [{ label: '变化区域', image_index: 1, box: [0.1, 0.2, 0.3, 0.4] }] },
          artifacts: [{ artifact_id: 'mask-after', kind: 'change_mask', download_url: '/api/v1/artifacts/mask-after/content' }],
        }],
      },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    const sources = container.querySelectorAll('.task-evidence-content .evidence-source-image');
    expect(sources).toHaveLength(2);
    expect(sources[0]?.getAttribute('src')).toBe('https://api.example/api/v1/assets/asset-before/preview');
    expect(sources[1]?.getAttribute('src')).toBe('https://api.example/api/v1/assets/asset-after/preview');
    expect(container.querySelector('.task-evidence-content .evidence-mask')).toBeNull();
    expect(screen.queryByText('变化检测掩膜')).toBeNull();
    expect(screen.getByLabelText('变化区域').closest('.evidence-image-frame')).toBe(sources[1]?.closest('.evidence-image-frame'));
  });

  it('rebuilds a single-input semantic comparison from a persisted nested outcome', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed',
      requested_module: null,
      assets: [
        { asset_id: 'asset-segmented', role: 'image' },
        { asset_id: 'asset-unused', role: 'image' },
      ],
      result: {
        response: '任务完成',
        results: [
          { module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] },
          { module_name: 'semantic_segmentation', status: 'success', summary: '语义分割完成', data: {}, artifacts: [{ artifact_id: 'segment-output', kind: 'segmentation_overlay', media_type: 'image/png', download_url: '/api/v1/artifacts/segment-output/content' }] },
        ],
      },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    const frames = container.querySelectorAll('.task-evidence-content .evidence-preview-images > .evidence-image-frame');
    expect(frames).toHaveLength(2);
    expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src')).toBe('https://api.example/api/v1/assets/asset-segmented/preview');
    expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src')).toBe('https://api.example/api/v1/artifacts/segment-output/content');
    expect(container.querySelector('.task-evidence-content .evidence-mask')).toBeNull();
    expect(container.textContent).not.toContain('asset-unused');
  });

  it('keeps a failed explicit semantic outcome visible when no output artifact was produced', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed', requested_module: 'semantic_segmentation',
      assets: [{ asset_id: 'asset-segmented', role: 'image' }],
      result: { response: '任务完成', results: [
        { module_name: 'image_captioning', status: 'success', summary: '描述完成', data: { caption: '港区影像' }, artifacts: [] },
        { module_name: 'semantic_segmentation', status: 'failed', summary: '模型未生成分割图', data: {}, artifacts: [] },
      ] },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('语义分割未生成可用结果')).toBeTruthy();
    expect(screen.getByText('模型输出')).toBeTruthy();
  });

  it('keeps automatic completed evidence source-only when change detection supplies a mask', () => {
    const { container } = render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      assets: [{ asset_id: 'asset-before', role: 'image' }, { asset_id: 'asset-after', role: 'image' }],
      result: { response: '任务完成', results: [
        { module_name: 'semantic_segmentation', status: 'failed', summary: '分割失败', data: {}, artifacts: [] },
        { module_name: 'change_detection', status: 'success', summary: '变化检测完成', data: {}, artifacts: [{ artifact_id: 'change-mask', kind: 'change_mask', download_url: '/api/v1/artifacts/change-mask/content' }] },
      ] },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText('变化检测掩膜')).toBeNull();
    expect(screen.queryByText('语义分割未生成可用结果')).toBeNull();
  });

  it('prefers a successful backend grounding overlay over a failed semantic result for an automatic task', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      assets: [{ asset_id: 'asset-scene', role: 'image' }],
      result: { response: '任务完成', results: [
        { module_name: 'semantic_segmentation', status: 'failed', summary: '分割失败', data: {}, artifacts: [] },
        { module_name: 'visual_grounding', status: 'partial', summary: '定位到候选区域', data: { bbox: [0.1, 0.2, 0.4, 0.6] }, artifacts: [{ artifact_id: 'grounding-result', kind: 'grounding_overlay', download_url: '/api/v1/artifacts/grounding-result/content' }] },
      ] },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByRole('img', { name: '视觉定位结果' }).getAttribute('src')).toBe('https://api.example/api/v1/artifacts/grounding-result/content');
    expect(screen.queryByLabelText('候选建筑')).toBeNull();
    expect(screen.queryByText('语义分割未生成可用结果')).toBeNull();
  });

  it('keeps evidence selection in backend result order when plan order differs', () => {
    render(<TaskEvidenceContent snapshot={snapshot({
      state: 'completed', requested_module: null,
      assets: [{ asset_id: 'asset-scene', role: 'image' }],
      result: {
        response: '任务完成',
        plan: [
          { task_id: 'step-grounding', label: '定位篮球场' },
          { task_id: 'step-counting', label: '统计飞机数量' },
        ],
        results: [
          { step_id: 'step-counting', module_name: 'object_counting', status: 'success', summary: '计数完成', data: { count: 3 }, artifacts: [{ artifact_id: 'counting-result', kind: 'counting_overlay', download_url: '/api/v1/artifacts/counting-result/content' }] },
          { step_id: 'step-grounding', module_name: 'visual_grounding', status: 'success', summary: '定位完成', data: { bbox: [0.1, 0.2, 0.4, 0.6] }, artifacts: [{ artifact_id: 'grounding-result', kind: 'grounding_overlay', download_url: '/api/v1/artifacts/grounding-result/content' }] },
        ],
      },
    })} apiBaseUrl="https://api.example" onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByRole('img', { name: '目标计数结果' }).getAttribute('src')).toBe('https://api.example/api/v1/artifacts/counting-result/content');
    expect(screen.queryByRole('img', { name: '视觉定位结果' })).toBeNull();
  });

  it('derives honest coarse-grained status copy from real task state and stage', () => {
    expect(taskStatusCopy(null)).toBe('正在创建任务、上传并提交');
    expect(taskStatusCopy(snapshot({ state: 'queued', stage: 'accepted' }))).toBe('任务已提交，等待模型 Worker');
    expect(taskStatusCopy(snapshot({ state: 'running', stage: 'composing' }))).toBe('正在整理结果');
    expect(taskStatusCopy(snapshot({ state: 'running', stage: 'step_running' }))).toBe('模型正在分析影像');
  });

  it('uses an indeterminate live region without invented progress claims', () => {
    const { container } = render(<TaskMainContent snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByRole('status').textContent).toContain('模型正在分析影像');
    expect(container.textContent).not.toMatch(/\d+%|剩余时间|00:0/);
  });

  it('maps real task stages to complete, current, and waiting timeline nodes', () => {
    render(<TaskMainContent snapshot={snapshot({ state: 'running', stage: 'composing' })} onCancel={vi.fn()} feedback={null} />);

    expect(screen.getByText('接收任务').closest('li')?.getAttribute('data-status')).toBe('complete');
    expect(screen.getByText('执行遥感分析').closest('li')?.getAttribute('data-status')).toBe('complete');
    expect(screen.getByText('整理结果与证据').closest('li')?.getAttribute('data-status')).toBe('current');
    expect(screen.queryByText(/\d+%|预计|00:/)).toBeNull();
  });

  it('renders task main and evidence content as fragments for stable dashboard slots', () => {
    const { container: main } = render(<TaskMainContent snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);
    const { container: evidence } = render(<TaskEvidenceContent snapshot={snapshot()} onCancel={vi.fn()} feedback={null} />);

    expect(main.querySelector(':scope > .task-main-content')).toBeTruthy();
    expect(main.querySelector('.hero-card')).toBeNull();
    expect(main.querySelector('.task-main-column')).toBeNull();
    expect(main.querySelector('.task-context')).toBeNull();
    expect(screen.getByRole('button', { name: '停止任务' }).closest('.task-main-content')).toBeTruthy();
    expect(evidence.querySelector(':scope > .task-evidence-content')).toBeTruthy();
    expect(evidence.querySelector('aside')).toBeNull();
    expect(evidence.querySelector('.task-evidence-column')).toBeNull();
    expect(evidence.querySelector('.right-background')).toBeNull();
    expect(evidence.textContent).not.toMatch(/任务证据|并排对比|叠加视图|结果图层|任务状态与结果证据/);
    expect(screen.getByRole('heading', { name: '执行信息' })).toBeTruthy();
    expect(evidence.querySelector('section.temporal-evidence')).toBeNull();
  });

  it('keeps task actions and both stable slots inside bounded scroll containers', () => {
    expect(appStyles).toMatch(/\.task-main-content\s*\{[^}]*position:\s*relative[^}]*min-height:\s*0[^}]*\}/);
    expect(appStyles).toMatch(/\.stop-task-button\s*\{[^}]*position:\s*static[^}]*align-self:\s*flex-end[^}]*\}/);

    for (const selector of ['.evidence-content-slot']) {
      const declarations = appStyles.match(new RegExp(`\\${selector}\\s*\\{([^}]*)\\}`))?.[1] ?? '';
      expect(declarations).toMatch(/min-height:\s*0/);
      expect(declarations).toMatch(/overflow-y:\s*auto/);
      expect(declarations).toMatch(/overflow-x:\s*hidden/);
    }

    expect(appStyles).toMatch(/\.evidence-content-slot\s*\{[^}]*flex:\s*1[^}]*\}/);
    expect(appStyles).toMatch(/\.task-evidence-content\s*\{[^}]*display:\s*contents[^}]*\}/);
    expect(appStyles).toMatch(/\.home-workspace-slot\s*\{[^}]*min-height:\s*0[^}]*flex:\s*1[^}]*\}/);
    expect(appStyles).toMatch(/\.home-workspace-slot\[data-mode='task'\]\s*\{[^}]*min-height:\s*0[^}]*overflow-x:\s*hidden[^}]*overflow-y:\s*auto[^}]*\}/);
    expect(appStyles).toMatch(/\.result-workbench-list\s*\{[^}]*min-height:\s*0[^}]*\}/);
  });

  it('styles every terminal restart action with a dedicated task hook', () => {
    const states = [
      snapshot({ state: 'failed', stage: 'failed' }),
      snapshot({ state: 'completed', stage: 'completed', result: { response: '完成', results: [] } }),
      snapshot({ state: 'completed', stage: 'completed', result: { response: '完成', results: [{ module_name: 'image_captioning', status: 'success', summary: '完成', data: { caption: '港区' }, artifacts: [] }] } }),
    ];

    for (const task of states) {
      const { unmount } = render(<TaskMainContent snapshot={task} onCancel={vi.fn()} onNewTask={vi.fn()} feedback={null} />);
      expect(screen.getByRole('button', { name: '重新分析' }).classList.contains('task-restart-button')).toBe(true);
      unmount();
    }

    expect(appStyles).toMatch(/\.task-restart-button\s*\{[^}]*border:\s*1px solid[^}]*color:\s*#(?:[0-9a-fA-F]{6})[^}]*background:[^}]*\}/);
    expect(appStyles).toMatch(/\.task-restart-button:hover\s*\{[^}]*\}/);
    expect(appStyles).toMatch(/\.task-restart-button:focus-visible\s*\{[^}]*outline:[^}]*\}/);
  });

  it('styles the live execution timeline and result reading widths', () => {
    expect(appStyles).toMatch(/\.execution-card\s*\{[^}]*height:\s*auto[^}]*min-height:\s*360px[^}]*\}/);
    expect(appStyles).toMatch(/\.execution-timeline\s*\{[^}]*display:\s*grid[^}]*\}/);
    expect(appStyles).toMatch(/\.execution-current-step\s*>\s*img\s*\{[^}]*position:\s*absolute[^}]*object-fit:\s*cover[^}]*\}/);
    expect(appStyles).toMatch(/\.result-summary-card\s*\{[^}]*max-width:\s*none[^}]*\}/);
    expect(appStyles).toMatch(/\.result-workbench-footer\s*\{[^}]*border-top:[^}]*\}/);
  });
});
