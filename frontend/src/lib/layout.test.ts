import { describe, expect, it } from 'vitest';
import { getHomeLayoutMode, getWideHomeColumns } from './layout';

describe('home dashboard responsive layout', () => {
  it('keeps all three Figma columns visible on a 1920px desktop canvas', () => {
    expect(getHomeLayoutMode(1920)).toBe('wide');
  });

  it('moves the evidence column below the task column on mid-width windows', () => {
    expect(getHomeLayoutMode(1440)).toBe('compact');
  });

  it('stacks all dashboard regions on narrow windows', () => {
    expect(getHomeLayoutMode(1024)).toBe('stacked');
  });

  it('allocates the complete 1920px browser width to the three dashboard columns', () => {
    expect(getWideHomeColumns(1920)).toEqual({ sidebar: 345, main: 984, evidence: 488, gap: 32, rightInset: 39 });
  });
});
