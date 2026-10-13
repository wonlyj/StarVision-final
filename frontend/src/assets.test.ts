import { describe, expect, it } from 'vitest';
// @ts-expect-error Vitest provides Node built-ins at runtime; the browser app intentionally omits Node types.
import { readFileSync } from 'node:fs';
import { localAssets } from './assets';

describe('local visual assets', () => {
  it('uses the independent evidence-card background instead of a cropped screenshot', () => {
    expect(localAssets.evidenceCardBackground).toBe('/local-assets/evidence-card-background.png');
  });

  it('registers the execution current-step background and the eight shortcut icons', () => {
    expect(localAssets.currentStep).toBe('/local-assets/current-step.png');
    for (const name of [
      'shortcutChangeDetection', 'shortcutChangeCaptioning', 'shortcutImageCaptioning', 'shortcutVisualQa',
      'shortcutVisualGrounding', 'shortcutObjectCounting', 'shortcutSceneClassification', 'shortcutSemanticSegmentation',
    ]) {
      expect(localAssets[name as keyof typeof localAssets]).toBe(`/local-assets/${name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`).replace('shortcut-', 'shortcut-')}.svg`);
    }
    expect(localAssets.uploadIcon).toBe('/local-assets/upload-icon.png');
    for (const name of ['evidence', 'rightFloor', 'checkmark', 'sidebarChange', 'sidebarCount', 'sidebarVqa']) {
      expect(name in localAssets).toBe(false);
    }
  });

  it('uses the active shortcut text green for every standalone shortcut SVG', () => {
    const filenames = [
      'shortcut-change-detection.svg', 'shortcut-change-captioning.svg', 'shortcut-image-captioning.svg', 'shortcut-visual-qa.svg',
      'shortcut-visual-grounding.svg', 'shortcut-object-counting.svg', 'shortcut-scene-classification.svg', 'shortcut-semantic-segmentation.svg',
    ];

    for (const filename of filenames) {
      const svg = readFileSync(`public/local-assets/${filename}`, 'utf8');
      expect(svg).toContain('stroke="#0fdbd1"');
      expect(svg).not.toContain('stroke="currentColor"');
    }
  });
});
