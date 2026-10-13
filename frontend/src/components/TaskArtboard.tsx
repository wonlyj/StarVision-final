import { useState } from 'react';
import { localAssets } from '../assets';
import type { AssetReference, TaskSnapshot } from '../lib/api';
import { moduleFormFor, type ModuleName } from '../lib/module-contract';
import { toResultPresentation, type ModuleResult } from '../lib/result-presentation';
import { isTerminal, taskRunState } from '../lib/task-state';
import { EvidencePreview, type EvidenceDisplayMode, type EvidenceSlots } from './EvidencePreview';
import { ResultWorkbench } from './ResultWorkbench';

export interface TaskContentProps {
  snapshot: TaskSnapshot | null;
  onCancel: () => Promise<void>;
  feedback: string | null;
  apiBaseUrl?: string;
  developmentSessionId?: string;
  onNewTask?: () => void;
}

const moduleNames = new Set<ModuleName>(['change_detection', 'change_captioning', 'image_captioning', 'visual_qa', 'visual_grounding', 'object_counting', 'scene_classification', 'semantic_segmentation']);

const executionStages = [
  { label: '接收任务', stage: 'received' },
  { label: '校验影像与参数', stage: 'validating' },
  { label: '等待模型 Worker', stage: 'queued' },
  { label: '执行遥感分析', stage: 'running' },
  { label: '整理结果与证据', stage: 'composing' },
] as const;

type ExecutionStageStatus = 'complete' | 'current' | 'waiting';

function executionStageIndex(snapshot: TaskSnapshot | null): number | null {
  const value = snapshot?.stage ?? snapshot?.state;
  if (value === 'composing' || value === 'step_completed') return 4;
  if (value === 'running' || value === 'task_started' || value === 'step_started' || value === 'step_running') return 3;
  if (value === 'queued' || value === 'task_queued') return 2;
  if (value === 'validating') return 1;
  if (value === 'accepted' || value === 'task_received') return 0;
  return null;
}

function executionTimeline(snapshot: TaskSnapshot | null): Array<(typeof executionStages)[number] & { status: ExecutionStageStatus }> {
  const currentIndex = executionStageIndex(snapshot);
  return executionStages.map((step, index) => ({
    ...step,
    status: currentIndex === null || index > currentIndex ? 'waiting' : index === currentIndex ? 'current' : 'complete',
  }));
}

function asModuleResult(value: unknown): ModuleResult | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const result = value as Record<string, unknown>;
  if (typeof result.module_name !== 'string' || !moduleNames.has(result.module_name as ModuleName)) return null;
  if (typeof result.status !== 'string' || typeof result.summary !== 'string') return null;
  if (!result.data || typeof result.data !== 'object' || Array.isArray(result.data) || !Array.isArray(result.artifacts)) return null;
  return result as unknown as ModuleResult;
}

interface ResultPlanItem {
  taskId: string;
  label?: string;
}

interface ResolvedModuleResult {
  result: ModuleResult;
  label?: string;
}

function asResultPlanItem(value: unknown): ResultPlanItem | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const plan = value as Record<string, unknown>;
  if (typeof plan.task_id !== 'string' || !plan.task_id.trim()) return null;
  const label = typeof plan.label === 'string' && plan.label.trim() ? plan.label.trim() : undefined;
  return { taskId: plan.task_id, label };
}

function outcomeResultCandidates(value: unknown, requestedModule: string | null | undefined): ModuleResult[] {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
  const outcome = value as Record<string, unknown>;
  const results = outcome.results;
  if (!Array.isArray(results)) return [];
  const candidates = results.flatMap((item) => {
    const result = asModuleResult(item);
    return result ? [result] : [];
  });
  if (requestedModule) {
    const selected = candidates.find((result) => result.module_name === requestedModule);
    return selected ? [selected] : [];
  }
  return candidates;
}

function outcomeModuleResults(value: unknown, requestedModule: string | null | undefined): ResolvedModuleResult[] {
  const candidates = outcomeResultCandidates(value, requestedModule);
  if (requestedModule) return candidates.map((result) => ({ result }));
  if (!value || typeof value !== 'object' || Array.isArray(value)) return [];
  const outcome = value as Record<string, unknown>;
  const plan = Array.isArray(outcome.plan)
    ? outcome.plan.flatMap((item) => {
      const record = asResultPlanItem(item);
      return record ? [record] : [];
    })
    : [];
  if (!plan.length) return candidates.map((result) => ({ result }));

  const used = new Set<number>();
  const ordered = plan.flatMap(({ taskId, label }) => candidates.flatMap((result, index) => {
    if (used.has(index) || result.step_id !== taskId) return [];
    used.add(index);
    return [{ result, label }];
  }));
  return [...ordered, ...candidates.flatMap((result, index) => used.has(index) ? [] : [{ result }])];
}

function taskEvidence(snapshot: TaskSnapshot | null, apiBaseUrl: string): {
  displayMode: EvidenceDisplayMode;
  slots: EvidenceSlots;
  assetPreviews: [string | null, string | null];
} {
  const assets = snapshot?.assets ?? [];
  const before = assets.find((asset) => asset.role === 'image_t1');
  const after = assets.find((asset) => asset.role === 'image_t2');
  const requestedModule = snapshot?.requested_module;
  const automatic = requestedModule == null;
  const genericAssets = (automatic ? assets : assets.filter((asset) => asset.role === 'image')).slice(0, 2);
  const explicitModule = requestedModule && moduleNames.has(requestedModule as ModuleName) ? requestedModule as ModuleName : null;
  const temporal = !automatic
    && (Boolean(before || after) || Boolean(explicitModule && moduleFormFor(explicitModule).evidenceMode === 'temporal'));
  const assetFile = (asset: AssetReference | undefined): File | null => asset
    ? new File([], asset.original_filename?.trim() || '未命名影像', { type: 'image/*' })
    : null;
  const previewUrl = (assetId: string | undefined): string | null => assetId
    ? apiBaseUrl.replace(/\/$/, '') + '/api/v1/assets/' + encodeURIComponent(assetId) + '/preview'
    : null;

  if (temporal) {
    return { displayMode: 'explicit-temporal', slots: [assetFile(before), assetFile(after)], assetPreviews: [previewUrl(before?.asset_id), previewUrl(after?.asset_id)] };
  }
  const selectedAssets = automatic ? genericAssets : genericAssets.slice(0, 1);
  return {
    displayMode: automatic ? 'generic' : 'single',
    slots: [assetFile(selectedAssets[0]), assetFile(selectedAssets[1])],
    assetPreviews: [previewUrl(selectedAssets[0]?.asset_id), previewUrl(selectedAssets[1]?.asset_id)],
  };
}

function evidencePresentation(results: ModuleResult[], apiBaseUrl: string) {
  const presentations = results.map((result) => toResultPresentation(result, apiBaseUrl));
  const usableStatus = (status: string | undefined) => status === 'success' || status === 'partial';
  const usableVisual = presentations.find((presentation) => (
    usableStatus(presentation.status)
    && (presentation.resultImageUrl || presentation.maskUrl || presentation.annotations?.length)
  ));
  const usableSegmentation = presentations.find((presentation) => (
    presentation.module === 'semantic_segmentation'
    && usableStatus(presentation.status)
    && presentation.resultImageUrl
  ));
  const segmentationFallback = presentations.find((presentation) => presentation.module === 'semantic_segmentation');
  return usableSegmentation ?? usableVisual ?? segmentationFallback ?? presentations[0] ?? null;
}

function resultOrigin(snapshot: TaskSnapshot | null): 'mock' | 'unknown' {
  const result = snapshot?.result;
  if (!result || typeof result !== 'object' || Array.isArray(result)) return 'unknown';
  if (result.mock === true) return 'mock';
  return 'unknown';
}

export function taskStatusCopy(snapshot: TaskSnapshot | null): string {
  if (!snapshot) return '正在创建任务、上传并提交';
  if (snapshot.state === 'queued' || snapshot.state === 'accepted') return '任务已提交，等待模型 Worker';
  if (snapshot.state === 'running' && (snapshot.stage === 'composing' || snapshot.stage === 'step_completed')) return '正在整理结果';
  if (snapshot.state === 'running') return '模型正在分析影像';
  if (snapshot.state === 'cancel_requested') return '正在取消任务';
  if (snapshot.state === 'cancelled') return '任务已取消';
  if (snapshot.state === 'failed') return '任务执行失败';
  if (snapshot.state === 'rejected') return '任务未被接受';
  if (snapshot.state === 'interrupted') return '任务执行已中断';
  return snapshot.stage || snapshot.state;
}

function snapshotErrorMessage(snapshot: TaskSnapshot): string | null {
  const result = snapshot.result;
  if (!result || typeof result !== 'object' || Array.isArray(result)) return null;
  const message = result.message;
  return typeof message === 'string' && message.trim() ? message : null;
}

function terminalCopy(snapshot: TaskSnapshot): { title: string; detail: string; action: string } | null {
  const error = snapshotErrorMessage(snapshot);
  if (snapshot.state === 'failed') return { title: '任务执行失败', detail: error ?? '模型未能完成本次分析，请检查输入后重新提交。', action: '重新分析' };
  if (snapshot.state === 'rejected') return { title: '任务未被接受', detail: error ?? '任务未通过服务端校验，请调整影像或参数后重新提交。', action: '重新分析' };
  if (snapshot.state === 'interrupted') return { title: '任务执行已中断', detail: error ?? '任务执行意外中断，请重新提交分析。', action: '重新分析' };
  if (snapshot.state === 'cancelled') return { title: '任务已取消', detail: '本次分析已停止，未生成最终结果。', action: '新建遥感任务' };
  return null;
}

export function TaskMainContent({ snapshot, onCancel, feedback, apiBaseUrl = '', developmentSessionId, onNewTask }: TaskContentProps) {
  const [cancelling, setCancelling] = useState(false);
  const results = outcomeModuleResults(snapshot?.result, snapshot?.requested_module);
  const terminal = snapshot ? terminalCopy(snapshot) : null;
  const origin = resultOrigin(snapshot);
  const cancel = async () => {
    if (!snapshot || cancelling || snapshot.cancel_requested || isTerminal(snapshot.state)) return;
    setCancelling(true);
    try { await onCancel(); } finally { setCancelling(false); }
  };

  return <section className="task-main-content">
    {terminal
      ? <section className="result-empty task-terminal-state" role="status"><h2>{terminal.title}</h2><p>{terminal.detail}</p><button className="task-restart-button" type="button" onClick={onNewTask}>{terminal.action}</button></section>
      : snapshot && isTerminal(snapshot.state) && results.length
      ? <section className="result-workbench-list" aria-label="任务模块结果">{results.map(({ result, label }, index) => <ResultWorkbench key={result.step_id ?? `${result.module_name}-${index}`} presentation={toResultPresentation(result, apiBaseUrl)} instruction={snapshot.content} requestLabel={label} resultOrigin={origin} developmentSessionId={developmentSessionId} apiBaseUrl={apiBaseUrl} />)}<button className="task-restart-button" type="button" onClick={onNewTask}>重新分析</button></section>
      : snapshot && isTerminal(snapshot.state)
        ? <section className="result-empty" role="status"><p>没有可展示的模块结果。</p><button className="task-restart-button" type="button" onClick={onNewTask}>重新分析</button></section>
        : <section className="execution-card" role="status" aria-live="polite"><div className="execution-heading"><h2>正在执行任务</h2></div><p className="execution-status-summary">{taskStatusCopy(snapshot)}</p><ol className="execution-timeline" aria-label="任务执行进度">{executionTimeline(snapshot).map((step) => <li key={step.stage} data-status={step.status}><span className="execution-timeline-marker" aria-hidden="true">{step.status === 'complete' ? '✓' : null}</span><div><b>{step.label}</b><em>{step.stage}</em></div></li>)}</ol><div className="execution-current-step"><img src={localAssets.currentStep} alt="" /><small>当前状态</small><p><span className="runtime-dot cyan" />{snapshot ? `状态：${snapshot.state} · 阶段：${snapshot.stage}` : '任务尚未取得服务端快照'}</p></div></section>}
    {!isTerminal(snapshot?.state ?? '') && snapshot?.state !== 'cancel_requested' ? <><div className="task-warning">停止后会先进入“正在停止”，等待 Worker 在安全边界结束当前推理。</div><button className="stop-task-button" type="button" onClick={cancel} disabled={!snapshot || cancelling || snapshot.cancel_requested}>{cancelling ? '停止中…' : '停止任务'}</button></> : null}
    {feedback && <p className="task-feedback" role="status">{feedback}</p>}
  </section>;
}

export function TaskEvidenceContent({ snapshot, apiBaseUrl = '', developmentSessionId }: TaskContentProps) {
  const results = outcomeResultCandidates(snapshot?.result, snapshot?.requested_module);
  const presentation = evidencePresentation(results, apiBaseUrl);
  const snapshotEvidence = taskEvidence(snapshot, apiBaseUrl);
  const evidence = presentation?.module === 'semantic_segmentation'
    ? { ...snapshotEvidence, displayMode: 'single' as const, slots: [snapshotEvidence.slots[0], null] as EvidenceSlots, assetPreviews: [snapshotEvidence.assetPreviews[0], null] as [string | null, string | null] }
    : snapshotEvidence;
  const moduleName = presentation?.module ?? results[0]?.module_name ?? snapshot?.requested_module ?? '遥感任务';
  const phase = taskRunState(snapshot?.state ?? 'accepted');
  const origin = resultOrigin(snapshot);
  const sourceLabel = origin === 'mock' ? '模拟任务' : '后端任务结果';

  return <div className="task-evidence-content"><EvidencePreview displayMode={evidence.displayMode} slots={evidence.slots} assetPreviews={evidence.assetPreviews} apiBaseUrl={apiBaseUrl} developmentSessionId={developmentSessionId} presentation={presentation} readOnly={Boolean(snapshot && isTerminal(snapshot.state))} onSelectSlot={() => undefined} /><section className="evidence-card execution-info"><img className="evidence-card-art" src={localAssets.evidenceCardBackground} alt="" /><div><h2>执行信息</h2><dl><dt>任务状态</dt><dd>{phase === 'running' ? '运行中' : phase === 'succeeded' ? '已完成' : phase === 'failed' ? '失败' : phase === 'cancelled' ? '已停止' : '等待中'}</dd><dt>模型模块</dt><dd>{moduleName}</dd><dt>执行设备</dt><dd>由后端任务调度决定</dd><dt>数据来源</dt><dd className="truth">{sourceLabel}</dd></dl></div></section></div>;
}
