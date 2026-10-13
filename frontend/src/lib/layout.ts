export type HomeLayoutMode = 'wide' | 'compact' | 'stacked';

export function getHomeLayoutMode(viewportWidth: number): HomeLayoutMode {
  if (viewportWidth >= 1536) return 'wide';
  if (viewportWidth >= 1100) return 'compact';
  return 'stacked';
}

export interface WideHomeColumns {
  sidebar: number;
  main: number;
  evidence: number;
  gap: number;
  rightInset: number;
}

const clamp = (value: number, minimum: number, maximum: number) => Math.min(Math.max(value, minimum), maximum);

export function getWideHomeColumns(viewportWidth: number): WideHomeColumns {
  const sidebar = clamp(viewportWidth * 0.1796875, 310, 420);
  const evidence = clamp(viewportWidth * (61 / 240), 400, 580);
  const gap = clamp(viewportWidth / 60, 20, 32);
  const rightInset = clamp(viewportWidth * 0.0203125, 24, 40);
  const main = Math.max(0, viewportWidth - sidebar - evidence - gap * 2 - rightInset);
  return { sidebar, main, evidence, gap, rightInset };
}
