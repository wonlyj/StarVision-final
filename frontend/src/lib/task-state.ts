export type TaskState =
  | 'accepted' | 'validating' | 'queued' | 'running' | 'cancel_requested'
  | 'completed' | 'partial' | 'failed' | 'cancelled' | 'rejected' | 'interrupted';

/** Browser-level task phases deliberately collapse the backend's detailed queue states. */
export type TaskRunState = 'submitted' | 'running' | 'succeeded' | 'failed' | 'cancelled';

interface TaskSnapshotLike {
  state: string;
  stage: string;
  updated_at: string;
}

interface TaskEventLike {
  event_id?: number;
  type: string;
  state?: unknown;
  stage?: unknown;
  timestamp?: unknown;
}

const terminalStates = new Set<TaskState>([
  'completed', 'partial', 'failed', 'cancelled', 'rejected', 'interrupted',
]);

export function isTerminal(state: string): boolean {
  return terminalStates.has(state as TaskState);
}

export function taskRunState(state: string): TaskRunState {
  if (state === 'completed' || state === 'partial') return 'succeeded';
  if (state === 'failed' || state === 'rejected' || state === 'interrupted') return 'failed';
  if (state === 'cancelled' || state === 'cancel_requested') return 'cancelled';
  if (state === 'running') return 'running';
  return 'submitted';
}

/**
 * Fold one SSE event into a task snapshot. Event ids prevent an old reconnect
 * replay from moving a task backwards after a newer/terminal update.
 */
export function applyTaskEvent<T extends TaskSnapshotLike>(
  snapshot: T,
  event: TaskEventLike,
  lastEventId?: number,
): { accepted: boolean; lastEventId: number | undefined; snapshot: T } {
  if (typeof event.event_id === 'number' && lastEventId !== undefined && event.event_id <= lastEventId) {
    return { accepted: false, lastEventId, snapshot };
  }
  if (isTerminal(snapshot.state)) return { accepted: false, lastEventId, snapshot };

  const state = eventState(event) ?? snapshot.state;
  const stage = typeof event.stage === 'string' ? event.stage : event.type;
  const updated_at = typeof event.timestamp === 'string' ? event.timestamp : snapshot.updated_at;
  return {
    accepted: true,
    lastEventId: typeof event.event_id === 'number' ? event.event_id : lastEventId,
    snapshot: { ...snapshot, state, stage, updated_at },
  };
}

function eventState(event: TaskEventLike): string | undefined {
  if (typeof event.state === 'string') return event.state;
  const states: Record<string, TaskState> = {
    task_received: 'accepted',
    task_queued: 'queued',
    task_started: 'running',
    task_completed: 'completed',
    task_failed: 'failed',
    task_cancelled: 'cancelled',
  };
  return states[event.type];
}

export function describeStage(stage: string, state?: string): string {
  const labels: Record<string, string> = {
    accepted: '已接收任务',
    validating: '正在校验影像与参数',
    queued: '正在等待 GPU Worker',
    running: '正在执行遥感分析',
    cancel_requested: '已请求停止任务',
    completed: '任务已完成',
    partial: '任务部分完成',
    failed: '任务执行失败',
    cancelled: '任务已取消',
    rejected: '任务被拒绝',
    interrupted: '任务被中断',
    task_received: '已接收任务',
    task_queued: '正在等待 GPU Worker',
    task_started: '正在执行遥感分析',
    task_completed: '正在整理结果与证据',
    task_failed: '任务执行失败',
  };
  return labels[stage] ?? labels[state ?? ''] ?? '正在同步任务状态';
}

export function statusColor(state: string): 'green' | 'cyan' | 'orange' | 'red' | 'muted' {
  if (state === 'completed') return 'green';
  if (state === 'failed' || state === 'rejected' || state === 'interrupted') return 'red';
  if (state === 'cancel_requested' || state === 'cancelled' || state === 'partial') return 'orange';
  if (state === 'running' || state === 'queued' || state === 'validating') return 'cyan';
  return 'muted';
}
