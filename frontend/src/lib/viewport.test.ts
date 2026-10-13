import { describe, expect, it } from 'vitest';
import { getArtboardScale, getViewportTransform } from './viewport';

describe('artboard viewport scaling', () => {
  it('fits the Figma 1487×1058 artboard inside a normal viewport', () => {
    expect(getArtboardScale(1487, 1058)).toBe(1);
    expect(getArtboardScale(1920, 920)).toBeCloseTo(920 / 1058);
  });

  it('counterbalances browser zoom-out CSS viewports instead of leaving a tiny canvas', () => {
    expect(getArtboardScale(7680, 4000)).toBeCloseTo(4000 / 1058);
  });
});

describe('aspect-ratio preserving viewport transform', () => {
  it('uses one scale factor so a wide viewport cannot stretch the Figma artboard', () => {
    expect(getViewportTransform(1768, 852)).toEqual({ x: 852 / 1058, y: 852 / 1058 });
  });
});
