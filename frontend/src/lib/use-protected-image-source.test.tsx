import { renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { useProtectedImageSource } from './use-protected-image-source';

describe('useProtectedImageSource', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('keeps the controlled URL unchanged in normal Cookie session mode', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    const { result } = renderHook(() => useProtectedImageSource(
      'http://api.test/api/v1/assets/a/preview',
      undefined,
      'http://api.test',
    ));

    expect(result.current).toEqual({ src: 'http://api.test/api/v1/assets/a/preview', loading: false, failed: false });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('loads protected images with the development session header and releases the Blob URL', async () => {
    const imageBlob = new Blob(['image'], { type: 'image/png' });
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, blob: vi.fn().mockResolvedValue(imageBlob) });
    const createObjectURL = vi.fn().mockReturnValue('blob:authenticated-image');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: createObjectURL });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: revokeObjectURL });

    const { result, unmount } = renderHook(() => useProtectedImageSource(
      'http://api.test/api/v1/artifacts/a/content',
      'development-session',
      'http://api.test',
    ));

    expect(result.current.loading).toBe(true);
    await waitFor(() => expect(result.current.src).toBe('blob:authenticated-image'));
    expect(fetchMock).toHaveBeenCalledWith('http://api.test/api/v1/artifacts/a/content', expect.objectContaining({
      credentials: 'include',
      headers: { 'X-Session-ID': 'development-session' },
      signal: expect.any(AbortSignal),
    }));
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:authenticated-image');
  });

  it('does not send the development session header to an untrusted image URL', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    const { result } = renderHook(() => useProtectedImageSource(
      'https://attacker.example/api/v1/artifacts/a/content',
      'development-session',
      'http://api.test',
    ));

    expect(result.current).toEqual({ src: undefined, loading: false, failed: true });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('reports a controlled protected-image request failure without creating a Blob URL', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: false, status: 401 });
    const createObjectURL = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: createObjectURL });

    const { result } = renderHook(() => useProtectedImageSource(
      '/api/v1/assets/a/preview',
      'development-session',
      'http://api.test',
    ));

    await waitFor(() => expect(result.current).toEqual({ src: undefined, loading: false, failed: true }));
    expect(fetchMock).toHaveBeenCalledWith(
      'http://api.test/api/v1/assets/a/preview',
      expect.objectContaining({ headers: { 'X-Session-ID': 'development-session' } }),
    );
    expect(createObjectURL).not.toHaveBeenCalled();
  });

  it('never exposes the previous Blob URL after the protected source changes', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({ ok: true, status: 200, blob: vi.fn().mockResolvedValue(new Blob(['first'])) })
      .mockReturnValueOnce(new Promise(() => undefined));
    const createObjectURL = vi.fn().mockReturnValue('blob:first-image');
    vi.stubGlobal('fetch', fetchMock);
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: createObjectURL });

    const renders: Array<{ src?: string; loading: boolean; failed: boolean }> = [];
    const { result, rerender, unmount } = renderHook(
      ({ sourceUrl }) => {
        const image = useProtectedImageSource(sourceUrl, 'development-session', 'http://api.test');
        renders.push(image);
        return image;
      },
      { initialProps: { sourceUrl: 'http://api.test/api/v1/artifacts/first/content' } },
    );
    await waitFor(() => expect(result.current.src).toBe('blob:first-image'));
    const renderBoundary = renders.length;

    rerender({ sourceUrl: 'http://api.test/api/v1/artifacts/second/content' });

    expect(renders.slice(renderBoundary)).not.toContainEqual(expect.objectContaining({ src: 'blob:first-image' }));
    expect(result.current).toEqual({ src: undefined, loading: true, failed: false });
    const firstSignal = fetchMock.mock.calls[0]?.[1]?.signal as AbortSignal;
    const secondSignal = fetchMock.mock.calls[1]?.[1]?.signal as AbortSignal;
    expect(firstSignal.aborted).toBe(true);
    expect(secondSignal.aborted).toBe(false);

    unmount();

    expect(secondSignal.aborted).toBe(true);
  });
});
