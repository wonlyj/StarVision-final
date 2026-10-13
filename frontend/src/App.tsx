import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { HomeArtboard, type HomeTaskSubmitRequest } from './components/HomeArtboard';
import { ResourceBay, type ResourceEvidenceItem, type ResourceHistoryItem, type ResourceHistoryStatus } from './components/ResourceBay';
import type { EvidenceSlots } from './components/EvidencePreview';
import {
  ApiError,
  cancelTask,
  createConversation,
  createMessageTask,
  createSession,
  executeModule,
  getTask,
  getCurrentSession,
  getServiceReadiness,
  listConversations,
  listMessages,
  listModules,
  listTasks,
  makeClientRequestId,
  streamTaskEvents,
  uploadAsset,
  type ApiConfig,
  type AssetReference,
  type ModuleCapability,
  type TaskSnapshot,
} from './lib/api';
import { assetRolesFor, parametersFor } from './lib/module-contract';
import { applyTaskEvent, isTerminal } from './lib/task-state';
import { getHomeLayoutMode, getWideHomeColumns } from './lib/layout';
import { getViewportTransform } from './lib/viewport';

const bootstrapConfig: ApiConfig = {
  baseUrl: import.meta.env.VITE_API_BASE_URL ?? '',
  conversationId: '',
  ...(import.meta.env.VITE_DEVELOPMENT_SESSION_ID
    ? { developmentSessionId: import.meta.env.VITE_DEVELOPMENT_SESSION_ID }
    : {}),
};

function getBrowserViewport() {
  const visual = window.visualViewport;
  return {
    width: visual?.width ?? window.innerWidth,
    height: visual?.height ?? window.innerHeight,
  };
}

function autoAssetRoles(assetIds: string[]): AssetReference[] {
  if (assetIds.length === 1) return [{ asset_id: assetIds[0], role: 'image' }];
  if (assetIds.length === 2) {
    return [
      { asset_id: assetIds[0], role: 'image_t1' },
      { asset_id: assetIds[1], role: 'image_t2' },
    ];
  }
  throw new Error('自动路由需要上传 1 或 2 张影像。');
}

function recentTaskTitle(task: TaskSnapshot): string {
  const content = task.content.trim();
  if (content && !content.startsWith('module:')) return content;

  for (const key of ['question', 'referring_expression', 'object_type']) {
    const value = task.parameters[key];
    if (typeof value === 'string' && value.trim()) return value.trim();
  }

  return task.requested_module ?? task.task_id;
}

export default function App() {
  const [taskId, setTaskId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<TaskSnapshot | null>(null);
  const [creatingTask, setCreatingTask] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const [connectionState, setConnectionState] = useState<'connecting' | 'connected' | 'degraded' | 'offline'>('connecting');
  const [modules, setModules] = useState<ModuleCapability[]>([]);
  const [moduleError, setModuleError] = useState<string | null>(null);
  const [modulesLoading, setModulesLoading] = useState(false);
  const [conversationEvidence, setConversationEvidence] = useState<ResourceEvidenceItem[]>([]);
  const [localEvidence, setLocalEvidence] = useState<ResourceEvidenceItem[]>([]);
  const [recentTasks, setRecentTasks] = useState<ResourceHistoryItem[]>([]);
  const [recentTasksStatus, setRecentTasksStatus] = useState<ResourceHistoryStatus>('loading');
  const [historyOpenRequest, setHistoryOpenRequest] = useState(0);
  const cancelRequestedRef = useRef(false);
  const taskStreamAbortRef = useRef<AbortController | null>(null);
  const taskRequestVersionRef = useRef(0);
  const taskIdRef = useRef<string | null>(null);
  const moduleRequestVersionRef = useRef(0);
  const historyRequestVersionRef = useRef(0);
  const serviceRequestVersionRef = useRef(0);
  const terminalHistoryRefreshRef = useRef(new Set<string>());
  const localEvidenceRef = useRef<Array<{ file: File; url: string } | null>>([null, null]);
  const [viewportTransform, setViewportTransform] = useState(() => getViewportTransform(window.innerWidth, window.innerHeight));
  const [homeLayout, setHomeLayout] = useState(() => getHomeLayoutMode(getBrowserViewport().width));
  const [homeColumns, setHomeColumns] = useState(() => getWideHomeColumns(getBrowserViewport().width));
  const taskConfig = useMemo<ApiConfig | null>(() => conversationId
    ? { ...bootstrapConfig, conversationId }
    : null, [conversationId]);

  const refreshResourceHistory = useCallback(async () => {
    const requestVersion = ++historyRequestVersionRef.current;
    setRecentTasksStatus('loading');
    try {
      const tasks = (await listTasks(bootstrapConfig, 20)).items.slice(0, 20);
      const history = tasks.map((task) => ({
        taskId: task.task_id,
        title: recentTaskTitle(task),
        state: task.state,
        updatedAt: task.updated_at,
      })).sort((left, right) => right.updatedAt.localeCompare(left.updatedAt));
      if (requestVersion === historyRequestVersionRef.current) {
        setRecentTasks(history);
        setRecentTasksStatus('ready');
        return tasks;
      }
      return [];
    } catch {
      if (requestVersion === historyRequestVersionRef.current) setRecentTasksStatus('error');
      return [];
    }
  }, []);

  const loadServiceReadiness = useCallback(async () => {
    const requestVersion = ++serviceRequestVersionRef.current;
    try {
      const readiness = await getServiceReadiness(bootstrapConfig);
      if (requestVersion === serviceRequestVersionRef.current) {
        setConnectionState(readiness.status === 'ready' ? 'connected' : 'degraded');
      }
    } catch {
      if (requestVersion === serviceRequestVersionRef.current) setConnectionState('offline');
    }
  }, []);

  const loadModuleCatalog = useCallback(async () => {
    const requestVersion = ++moduleRequestVersionRef.current;
    setModulesLoading(true);
    setModuleError(null);
    try {
      const catalog = await listModules(bootstrapConfig);
      if (requestVersion === moduleRequestVersionRef.current) setModules(catalog.items);
    } catch (error) {
      if (requestVersion === moduleRequestVersionRef.current) setModuleError(error instanceof ApiError ? error.message : '模块目录加载失败。');
    } finally {
      if (requestVersion === moduleRequestVersionRef.current) setModulesLoading(false);
    }
  }, []);

  const refreshRuntimeStatus = useCallback(() => {
    void loadModuleCatalog();
    void loadServiceReadiness();
  }, [loadModuleCatalog, loadServiceReadiness]);

  const refreshResourceBayStatus = useCallback(() => {
    void loadModuleCatalog();
    void loadServiceReadiness();
  }, [loadModuleCatalog, loadServiceReadiness]);

  const loadConversationEvidence = useCallback(async (currentConversationId: string) => {
    try {
      const response = await listMessages(bootstrapConfig, currentConversationId, 20);
      const seen = new Set<string>();
      const evidence: ResourceEvidenceItem[] = [];
      for (const message of response.items ?? []) for (const asset of message.assets ?? []) {
        const key = `${asset.asset_id}:${asset.role}`;
        if (seen.has(key)) continue;
        seen.add(key);
        evidence.push({ assetId: asset.asset_id, role: asset.role, filename: asset.original_filename?.trim() || '未命名影像', previewUrl: `${bootstrapConfig.baseUrl.replace(/\/$/, '')}/api/v1/assets/${encodeURIComponent(asset.asset_id)}/preview`, persisted: true, ...(message.task_id ? { taskId: message.task_id } : {}) });
      }
      setConversationEvidence(evidence);
    } catch { /* Supplemental evidence must not break the workspace. */ }
  }, []);

  const updateLocalEvidence = useCallback((slots: EvidenceSlots) => {
    const next = slots.map((file, index) => {
      const current = localEvidenceRef.current[index];
      if (!file) { if (current) URL.revokeObjectURL(current.url); return null; }
      if (current?.file === file) return current;
      if (current) URL.revokeObjectURL(current.url);
      return { file, url: URL.createObjectURL(file) };
    }) as Array<{ file: File; url: string } | null>;
    localEvidenceRef.current = next;
    const count = next.filter(Boolean).length;
    setLocalEvidence(next.flatMap((entry, index) => entry ? [{ assetId: `local:${index}`, role: count === 1 ? 'image' as const : index === 0 ? 'image_t1' as const : 'image_t2' as const, previewUrl: entry.url, filename: entry.file.name, persisted: false }] : []));
  }, []);

  useEffect(() => {
    const updateScale = () => {
      const viewport = getBrowserViewport();
      setViewportTransform(getViewportTransform(window.innerWidth, window.innerHeight));
      setHomeLayout(getHomeLayoutMode(viewport.width));
      setHomeColumns(getWideHomeColumns(viewport.width));
    };
    window.addEventListener('resize', updateScale);
    window.visualViewport?.addEventListener('resize', updateScale);
    return () => {
      window.removeEventListener('resize', updateScale);
      window.visualViewport?.removeEventListener('resize', updateScale);
    };
  }, []);

  useEffect(() => {
    let disposed = false;
    const bootstrap = async () => {
      try {
        let session;
        try {
          session = await getCurrentSession(bootstrapConfig);
        } catch (error) {
          if (!(error instanceof ApiError) || (error.status !== 401 && error.status !== 404)) throw error;
          session = await createSession(bootstrapConfig);
        }
        const conversations = await listConversations(bootstrapConfig);
        const conversation = conversations.items[0] ?? await createConversation(bootstrapConfig, 'StarVision 首页');
        if (disposed) return;
        setSessionId(session.session_id);
        setConversationId(conversation.conversation_id);
        setBootstrapError(null);
        if (!disposed) {
          refreshRuntimeStatus();
          const tasks = await refreshResourceHistory();
          if (disposed) return;
          const activeTask = tasks
            .filter((task) => !isTerminal(task.state))
            .sort((left, right) => right.updated_at.localeCompare(left.updated_at))[0];
          if (activeTask) {
            taskIdRef.current = activeTask.task_id;
            setTaskId(activeTask.task_id);
          }
        }
      } catch (error) {
        if (disposed) return;
        setConnectionState('offline');
        setBootstrapError(error instanceof ApiError ? error.message : '无法建立后端会话，请检查 API 服务。');
      }
    };
    void bootstrap();
    return () => { disposed = true; };
  }, [refreshResourceHistory, refreshRuntimeStatus]);

  useEffect(() => () => {
    moduleRequestVersionRef.current += 1;
    historyRequestVersionRef.current += 1;
    serviceRequestVersionRef.current += 1;
    for (const entry of localEvidenceRef.current) if (entry) URL.revokeObjectURL(entry.url);
    localEvidenceRef.current = [null, null];
  }, []);

  useEffect(() => {
    if (conversationId) void loadConversationEvidence(conversationId);
  }, [conversationId, loadConversationEvidence]);

  const submitHomeTask = useCallback(async (request: HomeTaskSubmitRequest) => {
    if (!taskConfig || !sessionId) throw new Error(bootstrapError ?? '正在建立服务会话，请稍后再发送任务。');
    const requestVersion = ++taskRequestVersionRef.current;
    setCreatingTask(true);
    setSnapshot(null);
    setFeedback(null);
    try {
      const files = request.slots.filter((file): file is File => file !== null);
      const assets = await Promise.all(files.map((file) => uploadAsset(taskConfig, file)));
      if (requestVersion !== taskRequestVersionRef.current) throw new Error('任务创建已停止。');
      const assetIds = assets.map((asset) => asset.asset_id);
      const accepted = request.moduleName === 'auto'
        ? await createMessageTask(taskConfig, {
          content: request.content,
          assets: autoAssetRoles(assetIds),
          clientRequestId: makeClientRequestId(),
        })
        : await executeModule(taskConfig, request.moduleName, {
          clientRequestId: makeClientRequestId(),
          conversationId: taskConfig.conversationId,
          content: request.content,
          assets: assetRolesFor(request.moduleName, assetIds),
          parameters: parametersFor(request.moduleName, request.content, request.parameterValues),
        });
      if (requestVersion !== taskRequestVersionRef.current) throw new Error('任务创建已停止。');
      taskIdRef.current = accepted.task_id;
      setTaskId(accepted.task_id);
      refreshRuntimeStatus();
      void loadConversationEvidence(taskConfig.conversationId);
      void refreshResourceHistory();
      return {
        taskId: accepted.task_id,
        assetPreviews: [assets[0]?.preview_url ?? null, assets[1]?.preview_url ?? null] as [string | null, string | null],
      };
    } finally {
      if (requestVersion === taskRequestVersionRef.current) setCreatingTask(false);
    }
  }, [bootstrapError, loadConversationEvidence, refreshResourceHistory, refreshRuntimeStatus, sessionId, taskConfig]);

  const startNewTask = useCallback(() => {
    taskStreamAbortRef.current?.abort();
    taskStreamAbortRef.current = null;
    taskRequestVersionRef.current += 1;
    taskIdRef.current = null;
    cancelRequestedRef.current = true;
    setCreatingTask(false);
    setTaskId(null);
    setSnapshot(null);
    setFeedback(null);
  }, []);

  useEffect(() => {
    if (!taskId) { setSnapshot(null); return; }
    const requestVersion = taskRequestVersionRef.current;
    cancelRequestedRef.current = false;
    const controller = new AbortController();
    taskStreamAbortRef.current = controller;
    let lastEventId: number | undefined;
    let reconnectAttempts = 0;
    const isCurrentTask = () => !controller.signal.aborted
      && taskRequestVersionRef.current === requestVersion
      && taskIdRef.current === taskId;
    const refreshAfterFirstTerminalSnapshot = (current: TaskSnapshot) => {
      if (!isTerminal(current.state) || terminalHistoryRefreshRef.current.has(current.task_id)) return;
      terminalHistoryRefreshRef.current.add(current.task_id);
      void refreshResourceHistory();
      refreshRuntimeStatus();
    };
    let stepCompletionReconcileTimer: ReturnType<typeof window.setTimeout> | undefined;
    const load = async () => {
      setFeedback('正在读取任务快照…');
      try {
        let current = await getTask(bootstrapConfig, taskId);
        if (!isCurrentTask()) return;
        setSnapshot(current);
        setFeedback(isTerminal(current.state) ? '任务状态已同步。' : '已连接任务状态流。');
        refreshAfterFirstTerminalSnapshot(current);
        let streamError: unknown;
        const reconcileTerminalSnapshotAfterCompletedStep = (eventId: number | undefined) => {
          if (stepCompletionReconcileTimer !== undefined) window.clearTimeout(stepCompletionReconcileTimer);
          stepCompletionReconcileTimer = window.setTimeout(async () => {
            if (!isCurrentTask() || isTerminal(current.state) || lastEventId !== eventId) return;
            try {
              const authoritative = await getTask(bootstrapConfig, taskId);
              if (!isCurrentTask() || lastEventId !== eventId || !isTerminal(authoritative.state)) return;
              current = authoritative;
              setSnapshot(current);
              setFeedback('任务状态已同步。');
              refreshAfterFirstTerminalSnapshot(current);
            } catch {
              // The live SSE stream remains the primary source; a later event can still complete the task UI.
            }
          }, 300);
        };
        while (!controller.signal.aborted && !isTerminal(current.state) && current.state !== 'cancel_requested' && !current.cancel_requested && !cancelRequestedRef.current) {
          try {
            await streamTaskEvents(bootstrapConfig, taskId, (event) => {
              const update = applyTaskEvent(current, event, lastEventId);
              if (!isCurrentTask() || !update.accepted) return;
              current = update.snapshot;
              lastEventId = update.lastEventId;
              setSnapshot(current);
              setFeedback(`已收到后台事件：${event.type}`);
              if (event.type === 'step_completed') reconcileTerminalSnapshotAfterCompletedStep(event.event_id);
            }, controller.signal, lastEventId);
            if (!isCurrentTask()) return;
            current = await getTask(bootstrapConfig, taskId);
            if (!isCurrentTask()) return;
            setSnapshot(current);
            refreshAfterFirstTerminalSnapshot(current);
          } catch (error) {
            if (!isCurrentTask()) return;
            streamError = error;
            current = await getTask(bootstrapConfig, taskId);
            if (!isCurrentTask()) return;
            setSnapshot(current);
            refreshAfterFirstTerminalSnapshot(current);
          }
          if (isTerminal(current.state) || current.state === 'cancel_requested' || current.cancel_requested || cancelRequestedRef.current) break;
          if (reconnectAttempts < 1) {
            reconnectAttempts += 1;
            setFeedback('任务状态流连接中断，正在使用最近事件续连…');
            continue;
          }
          streamError ??= new Error('SSE stream ended before the task reached a terminal state');
          break;
        }
        if (!isCurrentTask()) return;
        current = await getTask(bootstrapConfig, taskId);
        if (!isCurrentTask()) return;
        setSnapshot(current);
        setFeedback(streamError ? '任务状态流重连失败，已回读最新任务快照。' : '任务状态已同步。');
        refreshAfterFirstTerminalSnapshot(current);
      } catch (error) {
        if (!isCurrentTask()) return;
        setFeedback(error instanceof ApiError ? error.message : '任务状态流连接失败，请确认 API 与网络。');
      }
    };
    void load();
    return () => {
      controller.abort();
      if (stepCompletionReconcileTimer !== undefined) window.clearTimeout(stepCompletionReconcileTimer);
      if (taskStreamAbortRef.current === controller) taskStreamAbortRef.current = null;
    };
  }, [refreshResourceHistory, refreshRuntimeStatus, taskId]);

  const cancel = useCallback(async () => {
    if (!taskId) return;
    const cancellingTaskId = taskId;
    const requestVersion = taskRequestVersionRef.current;
    const isCurrentTask = () => taskRequestVersionRef.current === requestVersion && taskIdRef.current === cancellingTaskId;
    setFeedback('正在请求停止任务…');
    try {
      const next = await cancelTask(bootstrapConfig, cancellingTaskId);
      if (!isCurrentTask()) return;
      cancelRequestedRef.current = next.cancel_requested || next.state === 'cancel_requested' || next.state === 'cancelled';
      setSnapshot(next);
      setFeedback(next.cancel_requested ? '已向后端提交停止请求，Worker 会在安全边界结束。' : '任务已停止。');
      if (isTerminal(next.state) && !terminalHistoryRefreshRef.current.has(next.task_id)) {
        terminalHistoryRefreshRef.current.add(next.task_id);
        void refreshResourceHistory();
        refreshRuntimeStatus();
      }
    } catch (error) {
      if (!isCurrentTask()) return;
      setFeedback(error instanceof ApiError ? error.message : '停止请求未能发送。');
    }
  }, [refreshResourceHistory, refreshRuntimeStatus, taskId]);

  const selectHistoryTask = useCallback((nextTaskId: string) => {
    if (taskIdRef.current === nextTaskId) return;
    taskStreamAbortRef.current?.abort();
    taskStreamAbortRef.current = null;
    taskRequestVersionRef.current += 1;
    cancelRequestedRef.current = false;
    taskIdRef.current = nextTaskId;
    setCreatingTask(false);
    setSnapshot(null);
    setFeedback(null);
    setTaskId(nextTaskId);
  }, []);

  const snapshotEvidence = useMemo<ResourceEvidenceItem[]>(() => (snapshot?.assets ?? []).map((asset) => ({
    assetId: asset.asset_id,
    role: asset.role,
    filename: asset.original_filename?.trim() || '未命名影像',
    previewUrl: `${bootstrapConfig.baseUrl.replace(/\/$/, '')}/api/v1/assets/${encodeURIComponent(asset.asset_id)}/preview`,
    taskId: snapshot?.task_id,
    persisted: true,
  })), [snapshot]);

  const resourceEvidence = useMemo(() => {
    if (taskId) return snapshotEvidence;
    const seen = new Set<string>();
    const conversationRoles = new Set(conversationEvidence.map((item) => item.role));
    const visibleLocalEvidence = localEvidence.filter((item) => !conversationRoles.has(item.role));
    return [...conversationEvidence, ...visibleLocalEvidence].filter((item) => {
      const key = `${item.assetId}:${item.role}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [conversationEvidence, localEvidence, snapshotEvidence, taskId]);

  const resourceBay = <ResourceBay modules={modules} evidence={resourceEvidence} developmentSessionId={bootstrapConfig.developmentSessionId} apiBaseUrl={bootstrapConfig.baseUrl} modulesLoading={modulesLoading} modulesError={moduleError} onRetryModules={refreshRuntimeStatus} history={recentTasks} historyStatus={recentTasksStatus} requestedTab={{ tab: 'history', revision: historyOpenRequest }} onRetryHistory={() => void refreshResourceHistory()} onSelectTask={selectHistoryTask} />;

  const connectionLabel = connectionState === 'connected'
    ? '服务已连接'
    : connectionState === 'degraded'
      ? 'Worker 未就绪'
      : connectionState === 'offline'
        ? '服务不可用'
        : '连接中';

  return <div className="page-shell responsive-shell" data-home-layout={homeLayout} style={{ '--home-sidebar': `${homeColumns.sidebar}px`, '--home-main': `${homeColumns.main}px`, '--home-evidence': `${homeColumns.evidence}px`, '--home-gap': `${homeColumns.gap}px`, '--home-right-inset': `${homeColumns.rightInset}px`, '--artboard-scale': viewportTransform.x } as CSSProperties}><HomeArtboard onSubmitTask={submitHomeTask} moduleCatalog={modules} moduleCatalogStatus={modulesLoading ? 'loading' : moduleError ? 'error' : 'ready'} taskActive={creatingTask || Boolean(taskId)} taskSnapshot={snapshot} taskFeedback={feedback} onCancelTask={cancel} onNewTask={startNewTask} apiBaseUrl={bootstrapConfig.baseUrl} developmentSessionId={bootstrapConfig.developmentSessionId} connectionLabel={connectionLabel} resourceBay={resourceBay} resourceOpenRequest={historyOpenRequest} onResourceBayOpen={refreshResourceBayStatus} recentTasks={recentTasks} recentTasksStatus={recentTasksStatus} onRecentTaskSelect={selectHistoryTask} onViewAllHistory={() => setHistoryOpenRequest((revision) => revision + 1)} onLocalEvidenceChange={updateLocalEvidence} /></div>;
}
