import { useEffect, useId, useRef, useState } from 'react';
import type { AssetReference, ModuleCapability } from '../lib/api';
import type { TaskState } from '../lib/task-state';
import { useProtectedImageSource } from '../lib/use-protected-image-source';

export interface ResourceEvidenceItem {
  assetId: string;
  role: AssetReference['role'];
  previewUrl: string;
  filename?: string;
  taskId?: string;
  persisted?: boolean;
}

export interface ResourceHistoryItem {
  taskId: string;
  title: string;
  state: TaskState;
  updatedAt: string;
}

export type ResourceHistoryStatus = 'loading' | 'ready' | 'error';
type Tab = 'modules' | 'evidence' | 'history';

interface ResourceBayProps {
  modules: ModuleCapability[];
  evidence: ResourceEvidenceItem[];
  modulesLoading?: boolean;
  modulesError?: string | null;
  onRetryModules?: () => void;
  history: ResourceHistoryItem[];
  historyStatus: ResourceHistoryStatus;
  requestedTab?: { tab: Tab; revision: number };
  onRetryHistory: () => void;
  onSelectTask: (taskId: string) => void;
  developmentSessionId?: string;
  apiBaseUrl?: string;
}

export function moduleRuntimePresentation(module: ModuleCapability): { label: string; tone: 'available' | 'ready' | 'busy' | 'disabled' | 'unknown' } {
  if (!module.enabled) return { label: '不可用', tone: 'disabled' };

  switch (module.runtime_state) {
    case 'unloaded': return { label: '按需就绪', tone: 'available' };
    case 'ready': return { label: '已加载', tone: 'ready' };
    case 'busy': return { label: '推理中', tone: 'busy' };
    default: return { label: '状态未知', tone: 'unknown' };
  }
}

export function ResourceBay({ modules, evidence, modulesLoading = false, modulesError, onRetryModules, history, historyStatus, requestedTab, onRetryHistory, onSelectTask, developmentSessionId, apiBaseUrl }: ResourceBayProps) {
  const [tab, setTab] = useState<Tab>('modules');
  const lastRequestedRevisionRef = useRef(requestedTab?.revision ?? -1);
  const panelId = useId();

  useEffect(() => {
    if (!requestedTab || requestedTab.revision <= lastRequestedRevisionRef.current) return;
    lastRequestedRevisionRef.current = requestedTab.revision;
    setTab(requestedTab.tab);
  }, [requestedTab]);

  return <div className="resource-bay">
    <div className="resource-tabs" role="tablist" aria-label="资源类型">
      <button role="tab" aria-selected={tab === 'modules'} aria-controls={panelId} onClick={() => setTab('modules')}>模块状态</button>
      <button role="tab" aria-selected={tab === 'evidence'} aria-controls={panelId} onClick={() => setTab('evidence')}>当前影像</button>
      <button role="tab" aria-selected={tab === 'history'} aria-controls={panelId} onClick={() => setTab('history')}>历史任务</button>
    </div>
    <div id={panelId} role="tabpanel" className="resource-tabpanel">
      {tab === 'modules' && <>{modulesLoading && <p className="resource-empty" role="status">正在读取模块目录…</p>}{modulesError && <div className="resource-error" role="alert"><p>{modulesError}</p><button type="button" onClick={onRetryModules}>重试模块目录</button></div>}{!modulesLoading && !modulesError && (modules.length ? <ul className="resource-status-list">{modules.map((module) => { const presentation = moduleRuntimePresentation(module); return <li key={module.name}><div><code>{module.name}</code>{module.display_name && <small>{module.display_name}</small>}</div><span className={`resource-state resource-state--${presentation.tone}`}>{presentation.label}</span></li>; })}</ul> : <p className="resource-empty">暂无后端模块状态。</p>)}</>}
      {tab === 'evidence' && (evidence.length ? <ul className="resource-evidence-list">{evidence.map((item) => <li key={`${item.taskId ?? ''}-${item.assetId}-${item.role}`}><ResourceEvidenceImage item={item} developmentSessionId={developmentSessionId} apiBaseUrl={apiBaseUrl} /><div><strong>{item.filename ?? item.assetId}</strong><small>{item.persisted === false ? '待上传' : item.role}</small></div></li>)}</ul> : <p className="resource-empty">当前没有可展示的影像证据。</p>)}
      {tab === 'history' && <>{historyStatus === 'loading' && <p className="resource-empty" role="status">正在读取历史任务…</p>}{historyStatus === 'error' && <div className="resource-error" role="alert"><p>历史任务加载失败，请重试。</p><button type="button" onClick={onRetryHistory}>重试</button></div>}{historyStatus === 'ready' && history.length === 0 && <p className="resource-empty">暂无后端历史任务。</p>}{historyStatus === 'ready' && history.length > 0 && <ul className="resource-history-list">{history.map((item) => <li key={item.taskId}><button type="button" onClick={() => onSelectTask(item.taskId)} aria-label={`${item.title}，打开任务`}><strong>{item.title}</strong><span>{item.state}</span><small>{item.updatedAt}</small></button></li>)}</ul>}</>}
    </div>
  </div>;
}

function ResourceEvidenceImage({ item, developmentSessionId, apiBaseUrl }: { item: ResourceEvidenceItem; developmentSessionId?: string; apiBaseUrl?: string }) {
  const image = useProtectedImageSource(item.previewUrl, item.persisted === false ? undefined : developmentSessionId, apiBaseUrl);
  return image.src && !image.failed
    ? <img src={image.src} alt={item.filename ?? `${item.role} 影像`} />
    : <span className="resource-evidence-image-fallback" role="status">{image.loading ? '正在加载影像…' : '影像加载失败'}</span>;
}
