import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { localAssets } from '../assets';
import { quickModuleEntries } from '../lib/home-task';
import type { ModuleName } from '../lib/module-contract';
import type { ResourceHistoryItem, ResourceHistoryStatus } from './ResourceBay';

interface DashboardHeaderProps {
  subtitle: string;
  connectionLabel: string;
  taskTitle?: string;
  selectedFileCount?: number;
  resourceBay?: ReactNode;
  openRequest?: number;
  onResourceOpen?: () => void;
}

export function DashboardHeader({ subtitle, connectionLabel, resourceBay, openRequest = 0, onResourceOpen }: DashboardHeaderProps) {
  const [resourceOpen, setResourceOpen] = useState(false);
  const resourceTriggerRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const restoreFocusRef = useRef(false);
  const externalTriggerRef = useRef<HTMLElement | null>(null);
  const lastOpenRequestRef = useRef(openRequest);
  const panelId = useId();
  const closeResourcePanel = () => {
    restoreFocusRef.current = true;
    setResourceOpen(false);
  };

  useEffect(() => {
    if (resourceOpen) {
      closeButtonRef.current?.focus();
    } else if (restoreFocusRef.current) {
      (externalTriggerRef.current ?? resourceTriggerRef.current)?.focus();
      externalTriggerRef.current = null;
      restoreFocusRef.current = false;
    }
  }, [resourceOpen]);

  useEffect(() => {
    if (openRequest <= lastOpenRequestRef.current) return;
    lastOpenRequestRef.current = openRequest;
    externalTriggerRef.current = document.activeElement instanceof HTMLElement
      && document.activeElement !== document.body
      ? document.activeElement
      : null;
    setResourceOpen(true);
    onResourceOpen?.();
  }, [onResourceOpen, openRequest]);

  const toggleResourcePanel = () => {
    setResourceOpen((open) => {
      if (!open) onResourceOpen?.();
      return !open;
    });
  };

  return (
    <header className="dashboard-header">
      <div className="brand"><img src={localAssets.logo} alt="StarVision" /><strong>StarVision</strong><span>{subtitle}</span></div>
      <div className="header-actions"><span className="connection"><img src={localAssets.statusDot} alt="" />{connectionLabel}</span><button ref={resourceTriggerRef} className="resource-button" type="button" aria-haspopup="dialog" aria-expanded={resourceOpen} aria-controls={panelId} onClick={toggleResourcePanel}><img src={localAssets.resource} alt="" />资源舱</button></div>
      <section id={panelId} hidden={!resourceOpen} className="resource-status-panel" role="dialog" aria-label="资源舱" aria-modal="false" onKeyDown={(event) => { if (event.key === 'Escape') { event.preventDefault(); closeResourcePanel(); } }}>
        <header className="resource-status-heading"><div><small>资源舱</small><h2>真实资源状态</h2></div><button ref={closeButtonRef} type="button" aria-label="关闭资源舱" onClick={closeResourcePanel}>×</button></header>
        {resourceBay ?? <p className="resource-empty">暂无后端资源数据。</p>}
      </section>
    </header>
  );
}

interface DashboardSidebarProps {
  onNewTask?: () => void;
  selectedModule?: ModuleName | 'auto';
  onModuleSelect?: (module: ModuleName) => void;
  recentTasks?: ResourceHistoryItem[];
  recentTasksStatus?: ResourceHistoryStatus;
  onRecentTaskSelect?: (taskId: string) => void;
  onViewAllHistory?: () => void;
}

const moduleIconFor: Record<ModuleName, string> = {
  change_detection: localAssets.shortcutChangeDetection,
  change_captioning: localAssets.shortcutChangeCaptioning,
  image_captioning: localAssets.shortcutImageCaptioning,
  visual_qa: localAssets.shortcutVisualQa,
  visual_grounding: localAssets.shortcutVisualGrounding,
  object_counting: localAssets.shortcutObjectCounting,
  scene_classification: localAssets.shortcutSceneClassification,
  semantic_segmentation: localAssets.shortcutSemanticSegmentation,
};

export function formatRecentTaskTime(value: string, timeZone?: string): string {
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return value;
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
    ...(timeZone ? { timeZone } : {}),
  }).format(parsed);
}

export function DashboardSidebar({ onNewTask, selectedModule = 'auto', onModuleSelect, recentTasks = [], recentTasksStatus = 'ready', onRecentTaskSelect, onViewAllHistory }: DashboardSidebarProps) {
  return (
    <aside className="dashboard-sidebar" aria-label="任务导航">
      <button className="new-task-button" type="button" onClick={onNewTask}><img src={localAssets.newTask} alt="" />新建遥感任务</button>
      <p className="sidebar-caption">场景快速入口</p>
      <nav className="scene-entry-scroll" aria-label="模块快捷入口" tabIndex={0} data-visible-entries="3">{quickModuleEntries.map((entry) => <button
        aria-label={`选择${entry.label}模块`}
        aria-pressed={selectedModule === entry.module}
        className={`scene-entry ${selectedModule === entry.module ? 'is-active' : ''}`}
        data-module={entry.module}
        type="button"
        key={entry.module}
        onClick={() => onModuleSelect?.(entry.module)}
      ><img src={moduleIconFor[entry.module]} alt="" /><span>{entry.label}<small>{entry.detail}</small></span></button>)}</nav>
      <div className="sidebar-divider" />
      <p className="sidebar-caption">最近对话</p>
      <div className="recent-list">
        {recentTasksStatus === 'loading' && <p role="status">正在读取最近任务…</p>}
        {recentTasksStatus === 'error' && <p role="alert">最近任务加载失败。</p>}
        {recentTasksStatus === 'ready' && recentTasks.length === 0 && <p>暂无最近任务。</p>}
        {recentTasksStatus === 'ready' && recentTasks.slice(0, 3).map((task) => { const formattedTime = formatRecentTaskTime(task.updatedAt); return <div key={task.taskId}><button className="recent-task-button" type="button" onClick={() => onRecentTaskSelect?.(task.taskId)} aria-label={`${task.title}，${formattedTime}，打开任务`}><span className="recent-task-title" title={task.title}>{task.title}</span><time dateTime={task.updatedAt}>{formattedTime}</time></button></div>; })}
      </div>
      <button className="all-conversations" type="button" onClick={onViewAllHistory}>查看全部对话 <b>→</b></button>
      <div className="workspace-label"><img src={localAssets.workspace} alt="" />团队工作区 · 本地部署 <b>→</b></div>
    </aside>
  );
}
