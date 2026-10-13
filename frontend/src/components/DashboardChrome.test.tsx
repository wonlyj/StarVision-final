import { fireEvent, render, screen } from '@testing-library/react';
// @ts-expect-error Vitest provides Node built-ins at runtime; the browser app intentionally omits Node types.
import { readFileSync } from 'node:fs';
import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';
import { DashboardHeader, DashboardSidebar, formatRecentTaskTime } from './DashboardChrome';
import { ResourceBay } from './ResourceBay';

const appStyles = readFileSync('src/App.css', 'utf8');

describe('DashboardSidebar module shortcuts', () => {
  const shortcuts = [
    ['change_detection', '变化检测'],
    ['change_captioning', '变化描述'],
    ['image_captioning', '影像描述'],
    ['visual_qa', '视觉问答'],
    ['visual_grounding', '视觉定位'],
    ['object_counting', '目标计数'],
    ['scene_classification', '场景分类'],
    ['semantic_segmentation', '语义分割'],
  ] as const;

  it('keeps the eight-module navigation instead of legacy simulated task progress', () => {
    render(<DashboardSidebar />);

    const moduleButtons = shortcuts.map(([, label]) => screen.getByRole('button', { name: `选择${label}模块` }));
    expect(moduleButtons).toHaveLength(8);
    expect(screen.getByRole('button', { name: '新建遥感任务' })).not.toBe(moduleButtons[0]);
    expect(screen.queryByText('68%')).toBeNull();
    expect(screen.queryByText(/^运行中 ·/)).toBeNull();
  });

  it('announces selection and dispatches the selected module', () => {
    const onModuleSelect = vi.fn();
    render(<DashboardSidebar selectedModule="visual_grounding" onModuleSelect={onModuleSelect} />);

    const selected = screen.getByRole('button', { name: '选择视觉定位模块' });
    expect(selected.getAttribute('aria-pressed')).toBe('true');
    expect(selected.getAttribute('data-module')).toBe('visual_grounding');

    fireEvent.click(screen.getByRole('button', { name: '选择语义分割模块' }));
    expect(onModuleSelect).toHaveBeenCalledWith('semantic_segmentation');
  });

  it('uses one semantically distinct local icon for every module shortcut', () => {
    const { container } = render(<DashboardSidebar />);

    const expectedIcons = [
      ['变化检测', 'shortcut-change-detection.svg'],
      ['变化描述', 'shortcut-change-captioning.svg'],
      ['影像描述', 'shortcut-image-captioning.svg'],
      ['视觉问答', 'shortcut-visual-qa.svg'],
      ['视觉定位', 'shortcut-visual-grounding.svg'],
      ['目标计数', 'shortcut-object-counting.svg'],
      ['场景分类', 'shortcut-scene-classification.svg'],
      ['语义分割', 'shortcut-semantic-segmentation.svg'],
    ] as const;

    const sources = expectedIcons.map(([label, filename]) => {
      const icon = screen.getByRole('button', { name: `选择${label}模块` }).querySelector('img');
      expect(icon?.getAttribute('src')).toBe(`/local-assets/${filename}`);
      return icon?.getAttribute('src');
    });

    expect(new Set(sources).size).toBe(8);
    expect(container.querySelector('.scene-icon--count')).toBeNull();
    expect(container.querySelector('.scene-icon--vqa')).toBeNull();
  });

  it('keeps all eight shortcuts in a keyboard-accessible three-card scroll viewport', () => {
    const { container } = render(<DashboardSidebar />);
    const navigation = screen.getByRole('navigation', { name: '模块快捷入口' });

    expect(navigation.classList.contains('scene-entry-scroll')).toBe(true);
    expect(navigation.getAttribute('tabindex')).toBe('0');
    expect(navigation.getAttribute('data-visible-entries')).toBe('3');
    expect(navigation.getAttribute('style')).toBeNull();
    expect(navigation.querySelectorAll('button.scene-entry')).toHaveLength(8);

    const scrollRule = appStyles.match(/\.scene-entry-scroll\s*\{([^}]*)\}/)?.[1] ?? '';
    expect(scrollRule).toMatch(/max-height:\s*234px/);
    expect(scrollRule).toMatch(/overflow-x:\s*hidden/);
    expect(scrollRule).toMatch(/overflow-y:\s*auto/);
    expect(scrollRule).toMatch(/overscroll-behavior:\s*contain/);
    expect(scrollRule).toMatch(/scrollbar-width:\s*none/);
    expect(appStyles).toMatch(/\.scene-entry-scroll::?-webkit-scrollbar\s*\{[^}]*display:\s*none[^}]*\}/);
    expect(appStyles).toMatch(/\.scene-entry\s*\{[^}]*box-sizing:\s*border-box[^}]*max-width:\s*100%[^}]*min-width:\s*0[^}]*\}/);
    expect(appStyles).toMatch(/\.scene-entry\s*\{[^}]*height:\s*70px[^}]*margin:\s*0[^}]*padding:\s*10px\s+14px[^}]*\}/);
    expect(appStyles).toMatch(/\.home-dashboard\s+\.scene-entry\s*\{[^}]*width:\s*100%[^}]*max-width:\s*274px[^}]*margin:\s*0[^}]*\}/);
    expect(appStyles).toMatch(/data-home-layout='stacked'[^}]*\.scene-entry[^}]*\{[^}]*width:\s*100%[^}]*max-width:\s*none[^}]*\}/);
    expect(container.querySelector('.scene-entry-scroll')).toBe(navigation);
  });

  it('shows at most three real recent tasks and dispatches task and history selections', () => {
    const onRecentTaskSelect = vi.fn();
    const onViewAllHistory = vi.fn();
    render(<DashboardSidebar
      recentTasks={[
        { taskId: 'task-4', title: '第四个真实任务', state: 'running', updatedAt: '2026-08-13T08:04:00Z' },
        { taskId: 'task-3', title: '第三个真实任务', state: 'completed', updatedAt: '2026-08-13T08:03:00Z' },
        { taskId: 'task-2', title: '第二个真实任务', state: 'failed', updatedAt: '2026-08-13T08:02:00Z' },
        { taskId: 'task-1', title: '不应显示的第四条', state: 'completed', updatedAt: '2026-08-13T08:01:00Z' },
      ]}
      recentTasksStatus="ready"
      onRecentTaskSelect={onRecentTaskSelect}
      onViewAllHistory={onViewAllHistory}
    />);

    expect(screen.getByText('第四个真实任务')).toBeTruthy();
    expect(screen.getByText('第二个真实任务')).toBeTruthy();
    expect(screen.queryByText('不应显示的第四条')).toBeNull();
    expect(screen.queryByText('港区变化检测')).toBeNull();
    const recentTime = screen.getByText(formatRecentTaskTime('2026-08-13T08:04:00Z'));
    expect(recentTime.tagName).toBe('TIME');
    expect(recentTime.getAttribute('datetime')).toBe('2026-08-13T08:04:00Z');
    expect(recentTime.parentElement?.className).toBe('recent-task-button');
    expect(screen.getByText('第四个真实任务').className).toBe('recent-task-title');
    expect(screen.getByRole('button', { name: new RegExp(`第四个真实任务.*${recentTime.textContent}`) })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /第四个真实任务/ }));
    expect(onRecentTaskSelect).toHaveBeenCalledWith('task-4');
    fireEvent.click(screen.getByRole('button', { name: /查看全部对话/ }));
    expect(onViewAllHistory).toHaveBeenCalledTimes(1);
  });

  it('formats recent task timestamps in a caller-selected timezone', () => {
    expect(formatRecentTaskTime('2026-08-13T08:04:00Z', 'Asia/Shanghai')).toContain('16:04');
  });

  it('uses a transparent single-line recent-task layout with an ellipsis title and right-aligned white time', () => {
    const recentButtonRule = appStyles.match(/\.recent-task-button\s*\{([^}]*)\}/)?.[1] ?? '';
    const recentTitleRule = appStyles.match(/\.recent-task-title\s*\{([^}]*)\}/)?.[1] ?? '';
    const recentTimeRule = appStyles.match(/\.recent-task-button\s+time\s*\{([^}]*)\}/)?.[1] ?? '';

    expect(recentButtonRule).toMatch(/grid-template-columns:\s*minmax\(0,\s*1fr\)\s+auto/);
    expect(recentButtonRule).toMatch(/background:\s*transparent/);
    expect(recentButtonRule).toMatch(/border:\s*0/);
    expect(recentTitleRule).toMatch(/overflow:\s*hidden/);
    expect(recentTitleRule).toMatch(/text-overflow:\s*ellipsis/);
    expect(recentTitleRule).toMatch(/white-space:\s*nowrap/);
    expect(recentTimeRule).toMatch(/justify-self:\s*end/);
    expect(recentTimeRule).toMatch(/color:\s*#fff/);
  });

  it.each([
    ['loading', '正在读取最近任务…'],
    ['ready', '暂无最近任务。'],
    ['error', '最近任务加载失败。'],
  ] as const)('renders an honest %s recent-task state', (recentTasksStatus, message) => {
    render(<DashboardSidebar recentTasks={[]} recentTasksStatus={recentTasksStatus} />);
    expect(screen.getByText(message)).toBeTruthy();
    expect(screen.queryByText('港区变化检测')).toBeNull();
  });
});

describe('DashboardHeader resource status', () => {
  it('opens and closes a non-blocking panel containing the provided live resource bay', () => {
    render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" resourceBay={<p>后端实时资源</p>} />);
    const trigger = screen.getByRole('button', { name: '资源舱' });

    fireEvent.click(trigger);

    const dialog = screen.getByRole('dialog', { name: '资源舱' });
    expect(dialog.textContent).toContain('后端实时资源');
    expect(trigger.getAttribute('aria-controls')).toBe(dialog.id);

    fireEvent.click(screen.getByRole('button', { name: '关闭资源舱' }));
    expect(screen.queryByRole('dialog', { name: '资源舱' })).toBeNull();
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(trigger);
  });

  it('moves focus into the panel and restores it to the trigger after Escape', () => {
    render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" />);
    const trigger = screen.getByRole('button', { name: '资源舱' });

    trigger.focus();
    fireEvent.click(trigger);
    const closeButton = screen.getByRole('button', { name: '关闭资源舱' });
    expect(document.activeElement).toBe(closeButton);

    fireEvent.keyDown(closeButton, { key: 'Escape' });
    expect(screen.queryByRole('dialog', { name: '资源舱' })).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('opens the resource panel and focuses it when the external request revision increases', () => {
    const { rerender } = render(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" openRequest={0} resourceBay={<p>共享历史</p>} />);

    rerender(<DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel="服务已连接" openRequest={1} resourceBay={<p>共享历史</p>} />);

    expect(screen.getByRole('dialog', { name: '资源舱' })).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: '关闭资源舱' }));
  });

  it('restores focus to the connected external view-all trigger after Escape', () => {
    function ControlledHeader() {
      const [request, setRequest] = useState(0);
      return <><button type="button" onClick={() => setRequest((value) => value + 1)}>侧栏查看全部</button><DashboardHeader subtitle="工作台" connectionLabel="已连接" openRequest={request} /></>;
    }
    render(<ControlledHeader />);
    const externalTrigger = screen.getByRole('button', { name: '侧栏查看全部' });

    externalTrigger.focus();
    fireEvent.click(externalTrigger);
    const closeButton = screen.getByRole('button', { name: '关闭资源舱' });
    fireEvent.keyDown(closeButton, { key: 'Escape' });

    expect(document.activeElement).toBe(externalTrigger);
  });
});
