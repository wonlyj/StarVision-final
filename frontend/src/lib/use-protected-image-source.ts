import { useEffect, useState } from 'react';
import { controlledApiImageUrl } from './controlled-api-image-url';

export interface ProtectedImageSource {
  src?: string;
  loading: boolean;
  failed: boolean;
}

interface ProtectedImageState extends ProtectedImageSource {
  key: string;
}

/**
 * Resolves a protected API image to a short-lived Blob URL when the optional
 * development Header session is active. Normal Cookie sessions keep the
 * controlled URL so browsers can load and cache it directly.
 */
export function useProtectedImageSource(
  sourceUrl: string | undefined,
  developmentSessionId?: string,
  apiBaseUrl = '',
): ProtectedImageSource {
  const isLocalBlob = Boolean(sourceUrl?.startsWith('blob:'));
  const controlledSourceUrl = isLocalBlob
    ? sourceUrl
    : controlledApiImageUrl(sourceUrl, apiBaseUrl, 'either');
  const invalidSource = Boolean(sourceUrl && !controlledSourceUrl);
  const needsAuthenticatedFetch = Boolean(controlledSourceUrl && developmentSessionId && !isLocalBlob);
  const sourceKey = `${controlledSourceUrl ?? ''}\u0000${developmentSessionId ?? ''}\u0000${invalidSource}`;
  const desiredState: ProtectedImageState = {
    key: sourceKey,
    src: needsAuthenticatedFetch || invalidSource ? undefined : controlledSourceUrl,
    loading: needsAuthenticatedFetch,
    failed: invalidSource,
  };
  const [resolved, setResolved] = useState<ProtectedImageState>(desiredState);
  const current = resolved.key === sourceKey ? resolved : desiredState;

  useEffect(() => {
    if (invalidSource || !controlledSourceUrl || !developmentSessionId || isLocalBlob) {
      setResolved(desiredState);
      return undefined;
    }

    const controller = new AbortController();
    let objectUrl: string | undefined;
    setResolved(desiredState);

    void fetch(controlledSourceUrl, {
      credentials: 'include',
      headers: { 'X-Session-ID': developmentSessionId },
      signal: controller.signal,
    }).then(async (response) => {
      if (!response.ok) throw new Error(`Protected image request failed: ${response.status}`);
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(blob);
      setResolved({ key: sourceKey, src: objectUrl, loading: false, failed: false });
    }).catch((error: unknown) => {
      if (controller.signal.aborted || (error instanceof DOMException && error.name === 'AbortError')) return;
      setResolved({ key: sourceKey, src: undefined, loading: false, failed: true });
    });

    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [apiBaseUrl, controlledSourceUrl, developmentSessionId, invalidSource, isLocalBlob, sourceKey]);

  return { src: current.src, loading: current.loading, failed: current.failed };
}
