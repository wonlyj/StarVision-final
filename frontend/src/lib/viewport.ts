export const ARTBOARD_WIDTH = 1487;
export const ARTBOARD_HEIGHT = 1058;

/**
 * Figma uses a fixed desktop frame. Scale the complete frame, including its
 * transparent interaction layer, so browser zoom and viewport changes retain
 * its exact aspect ratio and hit-area alignment.
 */
export function getArtboardScale(viewportWidth: number, viewportHeight: number): number {
  return Math.max(0.1, Math.min(viewportWidth / ARTBOARD_WIDTH, viewportHeight / ARTBOARD_HEIGHT));
}

/**
 * Keep the Figma frame isotropic. A wide browser may expose surrounding
 * workspace, but it must never widen the design more than its height allows.
 */
export function getViewportTransform(viewportWidth: number, viewportHeight: number) {
  const scale = getArtboardScale(viewportWidth, viewportHeight);
  return {
    x: scale,
    y: scale,
  };
}
