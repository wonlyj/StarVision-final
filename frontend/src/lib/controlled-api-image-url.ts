export type ControlledApiImageKind = 'asset-preview' | 'artifact-content' | 'either';

const endpointPatterns: Record<ControlledApiImageKind, RegExp> = {
  'asset-preview': /^\/api\/v1\/assets\/[^/]+\/preview$/,
  'artifact-content': /^\/api\/v1\/artifacts\/[^/]+\/content$/,
  either: /^\/api\/v1\/(?:assets\/[^/]+\/preview|artifacts\/[^/]+\/content)$/,
};

/** Resolve one trusted Asset/Artifact image URL without accepting credentials or URL suffixes. */
export function controlledApiImageUrl(
  value: string | undefined,
  apiBaseUrl = '',
  kind: ControlledApiImageKind = 'either',
): string | undefined {
  if (!value) return undefined;
  try {
    if (value.includes('\\')) return undefined;
    const pageOrigin = typeof window === 'undefined' ? 'http://starvision.local' : window.location.origin;
    const apiOrigin = new URL(apiBaseUrl || pageOrigin, pageOrigin).origin;
    const isRelative = value.startsWith('/') && !value.startsWith('//');
    const url = new URL(value, apiOrigin);
    const isHttp = url.protocol === 'http:' || url.protocol === 'https:';
    const isAuthorizedOrigin = url.origin === apiOrigin;
    if (!isHttp || !isAuthorizedOrigin || url.username || url.password || url.search || url.hash) return undefined;
    if (!endpointPatterns[kind].test(url.pathname)) return undefined;
    return isRelative && url.origin === pageOrigin ? value : url.href;
  } catch {
    return undefined;
  }
}
