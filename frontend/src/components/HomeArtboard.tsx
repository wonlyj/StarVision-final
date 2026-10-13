import { type ChangeEvent, type FormEvent, type ReactNode, useRef, useState } from 'react';
import { localAssets } from '../assets';
import { homeTasks, quickModuleEntries, type HomeTaskKey } from '../lib/home-task';
import { moduleFormFor, parametersFor, type EvidenceMode, type ModuleFormField, type ModuleName } from '../lib/module-contract';
import { DashboardHeader, DashboardSidebar } from './DashboardChrome';
import { EvidencePreview, type EvidenceDisplayMode, type EvidenceSlots } from './EvidencePreview';
import { TaskEvidenceContent, TaskMainContent } from './TaskArtboard';
import type { ModuleCapability, TaskSnapshot } from '../lib/api';
import type { ResourceHistoryItem, ResourceHistoryStatus } from './ResourceBay';

export type ModuleSelection = ModuleName | 'auto';

export interface HomeTaskSubmitRequest {
  moduleName: ModuleSelection;
  content: string;
  slots: EvidenceSlots;
  parameterValues: Record<string, unknown>;
}

export interface HomeTaskSubmitResult {
  taskId: string;
  assetPreviews: [string | null, string | null];
}

interface HomeArtboardProps {
  onSubmitTask: (request: HomeTaskSubmitRequest) => Promise<HomeTaskSubmitResult>;
  moduleCatalog?: ModuleCapability[];
  moduleCatalogStatus?: 'loading' | 'ready' | 'error';
  taskSnapshot?: TaskSnapshot | null;
  taskFeedback?: string | null;
  taskActive?: boolean;
  onCancelTask?: () => Promise<void>;
  onNewTask?: () => void;
  apiBaseUrl?: string;
  developmentSessionId?: string;
  connectionLabel?: string;
  resourceBay?: ReactNode;
  resourceOpenRequest?: number;
  onResourceBayOpen?: () => void;
  recentTasks?: ResourceHistoryItem[];
  recentTasksStatus?: ResourceHistoryStatus;
  onRecentTaskSelect?: (taskId: string) => void;
  onViewAllHistory?: () => void;
  onLocalEvidenceChange?: (slots: EvidenceSlots) => void;
}

const defaultModuleCatalog: ModuleCapability[] = quickModuleEntries.map(({ module }) => ({ name: module, enabled: true, runtime_state: 'unloaded' }));

const capabilities: Array<{ key: HomeTaskKey; title: string; text: string; icon: string }> = [
  { key: 'change', title: '变化分析', text: '对比两期港区影像，标出新增建筑并生成变化描述', icon: localAssets.cardChange },
  { key: 'vqa', title: '视觉问答', text: '这张卫星图中主要是什么地物？判断依据是什么？', icon: localAssets.cardVqa },
  { key: 'count', title: '目标计数', text: '统计图中飞机数量，并在右侧影像中标注位置', icon: localAssets.cardCount },
];

const moduleLabels = Object.fromEntries(quickModuleEntries.map(({ module, label }) => [module, label])) as Record<ModuleName, string>;
const emptyEvidenceSlots = (): EvidenceSlots => [null, null];
const defaultModuleSelection: ModuleSelection = 'auto';
const defaultsFor = (moduleName: ModuleName): Record<string, unknown> => ({ ...moduleFormFor(moduleName).defaults });

function evidenceModeFor(selection: ModuleSelection): EvidenceMode {
  return selection === 'auto' ? 'temporal' : moduleFormFor(selection).evidenceMode;
}

function evidenceDisplayModeFor(selection: ModuleSelection): EvidenceDisplayMode {
  if (selection === 'auto') return 'generic';
  return moduleFormFor(selection).evidenceMode === 'temporal' ? 'explicit-temporal' : 'single';
}

function ParameterField({ field, value, onChange }: { field: ModuleFormField; value: unknown; onChange: (value: unknown) => void }) {
  const id = `parameter-${field.name}`;
  if (field.type === 'boolean') {
    return <label className="module-parameter module-parameter--boolean" htmlFor={id}>
      <input id={id} name={field.name} type="checkbox" checked={Boolean(value)} onChange={(event) => onChange(event.target.checked)} />
      <span>{field.label}</span>
    </label>;
  }
  if (field.enum) {
    return <label className="module-parameter" htmlFor={id}><span>{field.label}</span><select id={id} name={field.name} value={String(value ?? '')} onChange={(event) => onChange(event.target.value)}>
      {!field.required && <option value="">默认</option>}
      {field.enum.map((option) => <option key={option} value={option}>{option}</option>)}
    </select></label>;
  }
  return <label className="module-parameter" htmlFor={id}><span>{field.label}</span><input id={id} name={field.name} type={field.type === 'string' ? 'text' : 'number'} value={String(value ?? '')} min={field.minimum} max={field.maximum} step={field.type === 'integer' ? 1 : 'any'} onChange={(event) => onChange(event.target.value)} /></label>;
}

export function HomeArtboard({ onSubmitTask, moduleCatalog = defaultModuleCatalog, moduleCatalogStatus = 'ready', taskSnapshot = null, taskFeedback = null, taskActive = false, onCancelTask = async () => undefined, onNewTask, apiBaseUrl = '', developmentSessionId, connectionLabel = '连接中', resourceBay, resourceOpenRequest = 0, onResourceBayOpen, recentTasks = [], recentTasksStatus = 'ready', onRecentTaskSelect, onViewAllHistory, onLocalEvidenceChange }: HomeArtboardProps) {
  const [content, setContent] = useState('');
  const [selectedModule, setSelectedModule] = useState<ModuleSelection>(defaultModuleSelection);
  const [parameterValues, setParameterValues] = useState<Record<string, unknown>>({});
  const [evidenceSlots, setEvidenceSlots] = useState<EvidenceSlots>(emptyEvidenceSlots);
  const [assetPreviews, setAssetPreviews] = useState<[string | null, string | null]>([null, null]);
  const [submittedTaskContext, setSubmittedTaskContext] = useState<{ taskId: string; moduleName: ModuleSelection; content: string } | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const requestedSlotRef = useRef<0 | 1 | null>(null);
  const requestVersionRef = useRef(0);
  const evidenceMode = evidenceModeFor(selectedModule);
  const evidenceDisplayMode = evidenceDisplayModeFor(selectedModule);
  const selectedFiles = evidenceSlots.filter((file): file is File => file !== null);
  const explicitForm = selectedModule === 'auto' ? null : moduleFormFor(selectedModule);
  const taskTitle = selectedModule === 'auto' ? '新建遥感任务' : `新建${moduleLabels[selectedModule]}任务`;
  const activeTaskModule = taskSnapshot
    ? taskSnapshot.requested_module ?? 'auto_route'
    : selectedModule === 'auto' ? 'auto_route' : selectedModule;
  const submittedContextMatches = Boolean(taskSnapshot && submittedTaskContext?.taskId === taskSnapshot.task_id);
  const activeTaskBrief = submittedContextMatches
    ? submittedTaskContext!.content
    : taskSnapshot?.content || content.trim() || '正在创建可追踪的遥感分析任务。';
  const activeTaskAssets = taskSnapshot?.assets.map((asset) => `${asset.role}: ${asset.original_filename?.trim() || '未命名影像'}`).join(' · ') ?? '';
  const selectedCapability = selectedModule === 'auto' ? undefined : moduleCatalog.find((module) => module.name === selectedModule);
  const autoRoutingNotice = selectedModule === 'auto'
    ? moduleCatalogStatus === 'loading'
      ? '正在读取模块目录，自动路由仍可继续提交。'
      : moduleCatalogStatus === 'error'
        ? '模块目录不可用，自动路由仍可继续提交。'
        : undefined
    : undefined;
  const availabilityMessage = selectedModule === 'auto'
    ? moduleCatalogStatus === 'ready' && !moduleCatalog.some((module) => module.enabled)
      ? '当前没有可用模块，无法使用自动路由。'
      : undefined
    : moduleCatalogStatus === 'loading'
      ? `正在读取模块目录，暂时无法提交${moduleLabels[selectedModule]}任务。`
      : moduleCatalogStatus === 'error'
        ? `模块目录不可用，暂时无法提交${moduleLabels[selectedModule]}任务。`
        : !selectedCapability
          ? `模块目录中未提供${moduleLabels[selectedModule]}模块，无法提交任务。`
          : !selectedCapability.enabled
            ? `${selectedCapability.display_name ?? moduleLabels[selectedModule]}模块已禁用（状态：${selectedCapability.runtime_state ?? 'disabled'}），无法提交任务。`
            : undefined;

  const updateEvidenceSlots = (next: EvidenceSlots) => {
    setEvidenceSlots(next);
    onLocalEvidenceChange?.(next);
  };

  const invalidatePendingRequest = () => {
    requestVersionRef.current += 1;
    setPending(false);
  };

  const applyModule = (moduleName: ModuleSelection, preserveEvidence = true) => {
    invalidatePendingRequest();
    setSelectedModule(moduleName);
    setParameterValues(moduleName === 'auto' ? {} : defaultsFor(moduleName));
    const sourceSlots = preserveEvidence ? evidenceSlots : emptyEvidenceSlots();
    updateEvidenceSlots(evidenceModeFor(moduleName) === 'single' ? [sourceSlots[0], null] : sourceSlots);
    setAssetPreviews((previews) => {
      const sourcePreviews: [string | null, string | null] = preserveEvidence ? previews : [null, null];
      return evidenceModeFor(moduleName) === 'single' ? [sourcePreviews[0], null] : sourcePreviews;
    });
    setFeedback(null);
  };

  const changeFile = (event: ChangeEvent<HTMLInputElement>) => {
    const maxFiles = evidenceMode === 'single' ? 1 : 2;
    const files = Array.from(event.target.files ?? []).slice(0, maxFiles);
    const selectionCount = event.target.files?.length ?? 0;
    const requestedSlot = requestedSlotRef.current;
    requestedSlotRef.current = null;
    event.target.value = '';
    if (!files.length) return;
    const nextSlots = [...evidenceSlots] as EvidenceSlots;
    if (requestedSlot !== null) {
      nextSlots[requestedSlot] = files[0];
    } else if (evidenceMode === 'single') {
      nextSlots[0] = files[0];
    } else {
      for (const file of files) {
        const emptyIndex = nextSlots.findIndex((slot) => slot === null);
        if (emptyIndex === -1) break;
        nextSlots[emptyIndex] = file;
      }
    }
    invalidatePendingRequest();
    updateEvidenceSlots(nextSlots);
    setAssetPreviews([null, null]);
    setSubmittedTaskContext(null);
    setFeedback(selectionCount > maxFiles ? `一次最多上传 ${maxFiles} 张影像。` : null);
  };

  const selectEvidenceSlot = (index: 0 | 1) => {
    requestedSlotRef.current = index;
    inputRef.current?.click();
  };

  const removeEvidenceSlot = (index: 0 | 1) => {
    if (!evidenceSlots[index]) return;
    invalidatePendingRequest();
    const nextSlots = [...evidenceSlots] as EvidenceSlots;
    nextSlots[index] = null;
    updateEvidenceSlots(nextSlots);
    setAssetPreviews((previews) => {
      const next = [...previews] as [string | null, string | null];
      next[index] = null;
      return next;
    });
    setFeedback(null);
  };

  const resetLocal = () => {
    invalidatePendingRequest();
    setSelectedModule(defaultModuleSelection);
    setParameterValues({});
    updateEvidenceSlots(emptyEvidenceSlots());
    setAssetPreviews([null, null]);
    setSubmittedTaskContext(null);
    setContent('');
    setFeedback(null);
    requestedSlotRef.current = null;
  };

  const reset = () => {
    resetLocal();
    onNewTask?.();
  };

  const selectTask = (key: HomeTaskKey) => {
    if (taskActive) {
      applyModule(homeTasks[key].module, false);
      setContent('');
      requestedSlotRef.current = null;
      onNewTask?.();
      return;
    }
    applyModule(homeTasks[key].module);
  };

  const selectQuickModule = (moduleName: ModuleName) => {
    if (taskActive) {
      applyModule(moduleName, false);
      setContent('');
      requestedSlotRef.current = null;
      onNewTask?.();
      return;
    }
    applyModule(moduleName);
  };

  const validateEvidence = (): string | undefined => {
    if (selectedModule === 'auto') {
      return selectedFiles.length >= 1 && selectedFiles.length <= 2 ? undefined : '自动路由需要上传 1 或 2 张影像。';
    }
    if (evidenceMode === 'temporal') {
      return evidenceSlots[0] && evidenceSlots[1] ? undefined : '该模块需要上传前时相与后时相两张影像。';
    }
    return evidenceSlots[0] ? undefined : '该模块需要上传 1 张输入影像。';
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const instruction = content.trim();
    if (pending) return;
    if (availabilityMessage) {
      setFeedback(availabilityMessage);
      return;
    }
    if (!instruction) {
      setFeedback('请描述任务后再发送。');
      return;
    }
    const evidenceError = validateEvidence();
    if (evidenceError) {
      setFeedback(evidenceError);
      return;
    }
    if (selectedModule !== 'auto') {
      try {
        parametersFor(selectedModule, instruction, parameterValues);
      } catch (error) {
        setFeedback(error instanceof Error ? error.message : '模块参数校验失败。');
        return;
      }
    }

    const requestVersion = requestVersionRef.current;
    setPending(true);
    setFeedback(null);
    try {
      const result = await onSubmitTask({ moduleName: selectedModule, content: instruction, slots: evidenceSlots, parameterValues });
      if (requestVersion === requestVersionRef.current) {
        setSubmittedTaskContext({ taskId: result.taskId, moduleName: selectedModule, content: instruction });
        setAssetPreviews(result.assetPreviews);
        setFeedback(`任务已创建：${result.taskId}`);
      }
    } catch (error) {
      if (requestVersion === requestVersionRef.current) {
        setFeedback(error instanceof Error ? error.message : '任务创建失败，请检查后端服务。');
      }
    } finally {
      if (requestVersion === requestVersionRef.current) setPending(false);
    }
  };

  return <main className="dashboard home-dashboard" aria-label="StarVision 工作台">
    <DashboardHeader subtitle="多模态遥感智能工作台" connectionLabel={connectionLabel} resourceBay={resourceBay} openRequest={resourceOpenRequest} onResourceOpen={onResourceBayOpen} />
    <div className="dashboard-grid">
      <DashboardSidebar onNewTask={reset} selectedModule={selectedModule} onModuleSelect={selectQuickModule} recentTasks={recentTasks} recentTasksStatus={recentTasksStatus} onRecentTaskSelect={onRecentTaskSelect} onViewAllHistory={onViewAllHistory} />
      <section className="home-main-column">
        <section className="hero-card"><img src={localAssets.heroSatellite} alt="卫星观测地球" /><div><h1>{taskActive ? activeTaskModule : taskTitle}</h1><p>{taskActive ? activeTaskBrief : '描述任务、选择模块与影像后，系统会创建可追踪的遥感分析任务。'}</p>{taskActive && activeTaskAssets ? <small className="hero-task-assets">{activeTaskAssets}</small> : null}</div>{taskActive && taskSnapshot ? <code className="hero-task-id">{taskSnapshot.task_id}</code> : null}</section>
        <div className="home-workspace-slot" data-mode={taskActive ? 'task' : 'edit'} {...(taskActive ? { tabIndex: 0, 'data-testid': 'home-workspace-scroll', 'aria-label': '任务内容' } : {})}>
        {taskActive ? <TaskMainContent snapshot={taskSnapshot} onCancel={onCancelTask} onNewTask={reset} feedback={taskFeedback} apiBaseUrl={apiBaseUrl} developmentSessionId={developmentSessionId} /> : <>
        <section className="mission-panel" aria-labelledby="mission-title">
          <img className="mission-map" src={localAssets.topography} alt="" />
          <div className="mission-content"><img className="target-icon" src={localAssets.target} alt="" /><h2 id="mission-title">今天想分析哪一片地表？</h2><p>上传单景或双时相影像，也可以先描述任务目标。</p>
            <div className="capability-grid">{capabilities.map((item) => <button className="capability-card" type="button" key={item.key} aria-pressed={selectedModule === homeTasks[item.key].module} onClick={() => selectTask(item.key)}><img src={item.icon} alt="" /><h3>{item.title}</h3><p>{item.text}</p><b>›</b></button>)}</div>
            <div className="privacy-note"><img className="privacy-note-icon" src={localAssets.info} alt="" />影像与任务记录默认保存在本地项目空间，不上传第三方服务。</div>
          </div>
        </section>
        <form className="task-composer-panel" onSubmit={submit}>
          <div className="module-config"><label>执行模块<select name="module" value={selectedModule} onChange={(event) => applyModule(event.target.value as ModuleSelection)}><option value="auto">自动路由（自然语言）</option>{quickModuleEntries.map(({ module, label }) => <option key={module} value={module}>{label}</option>)}</select></label>
            {explicitForm ? <div className="module-parameter-fields">{explicitForm.fields.map((field) => <ParameterField key={field.name} field={field} value={parameterValues[field.name]} onChange={(value) => setParameterValues((values) => ({ ...values, [field.name]: value }))} />)}</div> : null}
          </div>
          <textarea aria-label="遥感任务描述" value={content} onChange={(event) => { invalidatePendingRequest(); setContent(event.target.value); setFeedback(null); }} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} placeholder="描述你的遥感任务…" />
          <div className="composer-actions"><input ref={inputRef} aria-label="上传影像" className="visually-hidden" type="file" multiple={evidenceMode === 'temporal'} accept=".tif,.tiff,.png,.jpg,.jpeg" onChange={changeFile} />
            <button className="composer-tool" type="button" onClick={() => { requestedSlotRef.current = null; inputRef.current?.click(); }}><img src={localAssets.composerUpload} alt="" />上传影像</button>
            <button className="composer-tool" type="button" aria-pressed={selectedModule === 'auto'} onClick={() => applyModule('auto')}><img src={localAssets.composerModel} alt="" />自动选择模型</button>
            <button className="send-task-button" type="submit" aria-label="发送任务" disabled={!content.trim() || !selectedFiles.length || pending || Boolean(availabilityMessage)}><img src={localAssets.composerSend} alt="" />{pending ? '创建中' : '发送任务'}</button>
          </div>
          <p className="composer-hint">{selectedFiles.length ? `已选择：${selectedFiles.map((file) => file.name).join('、')}` : '描述任务后上传影像；支持 GeoTIFF / PNG / JPG'}</p>
          {(availabilityMessage || autoRoutingNotice) && <p className="composer-feedback" role="status">{availabilityMessage || autoRoutingNotice}</p>}
          {feedback && <p className="composer-feedback" role="alert">{feedback}</p>}
        </form>
        </>}
        </div>
      </section>
      <aside className="evidence-column" aria-label="影像与证据">
        <img className="right-background" src={localAssets.rightBackground} alt="" />
        <div className="evidence-column-content"><h2>影像与证据</h2><p>任务结果将在此处与原始影像对照显示</p>
          <div className="evidence-content-slot" tabIndex={0} data-testid="evidence-content-scroll" aria-label="影像与证据内容">
          {taskActive && taskSnapshot ? <TaskEvidenceContent snapshot={taskSnapshot} onCancel={onCancelTask} feedback={taskFeedback} apiBaseUrl={apiBaseUrl} developmentSessionId={developmentSessionId} /> : <>
          <EvidencePreview apiBaseUrl={apiBaseUrl} developmentSessionId={developmentSessionId} displayMode={evidenceDisplayMode} slots={evidenceSlots} assetPreviews={assetPreviews} onSelectSlot={selectEvidenceSlot} onRemoveSlot={removeEvidenceSlot} />
          <section className="evidence-card"><img className="evidence-card-art" src={localAssets.evidenceCardBackground} alt="" /><div><h3>证据优先</h3><p>检测框、变化掩膜、定位点和回答都将会与原图同步联动；测量值与目标值明确区分。</p></div><small className="evidence-support">支持：变化检测 · 变化描述 · 影像描述 · 视觉问答 · 视觉定位 · 目标计数 · 场景分类 · 语义分割</small></section>
          </>}
          </div>
        </div>
      </aside>
    </div>
  </main>;
}
