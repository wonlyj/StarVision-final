import { describe, expect, it } from 'vitest';
import { applyTaskEvent, describeStage, isTerminal, taskRunState } from './task-state';

describe('task state presentation', () => {
  it('maps backend lifecycle states to the five browser run states', () => {
    expect(taskRunState('accepted')).toBe('submitted');
    expect(taskRunState('running')).toBe('running');
    expect(taskRunState('completed')).toBe('succeeded');
    expect(taskRunState('failed')).toBe('failed');
    expect(taskRunState('cancelled')).toBe('cancelled');
  });

  it('recognizes backend terminal states', () => {
    expect(isTerminal('completed')).toBe(true);
    expect(isTerminal('cancelled')).toBe(true);
    expect(isTerminal('running')).toBe(false);
  });

  it('applies a terminal SSE event and records its event id for reconnects', () => {
    const current = { state: 'running', stage: 'task_started', updated_at: 'before', task_id: 'task-1' };

    expect(applyTaskEvent(current, {
      event_id: 12,
      type: 'task_completed',
      timestamp: 'after',
    }, 11)).toEqual({
      accepted: true,
      lastEventId: 12,
      snapshot: { ...current, state: 'completed', stage: 'task_completed', updated_at: 'after' },
    });
  });

  it('rejects a late SSE event so terminal state cannot regress', () => {
    const completed = { state: 'completed', stage: 'task_completed', updated_at: 'after', task_id: 'task-1' };

    expect(applyTaskEvent(completed, {
      event_id: 11,
      type: 'task_started',
      state: 'running',
      timestamp: 'before',
    }, 12)).toEqual({ accepted: false, lastEventId: 12, snapshot: completed });
  });

  it('maps worker stages to user-facing progress text', () => {
    expect(describeStage('task_started')).toContain('执行');
  });
});
