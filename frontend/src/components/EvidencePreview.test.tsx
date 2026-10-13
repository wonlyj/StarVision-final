import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { EvidencePreview } from './EvidencePreview';

const file = (name: string) => new File(['image'], name, { type: 'image/png' });

describe('EvidencePreview', () => {
  it('shows one selected image in the evidence preview', () => {
    const { container } = render(<EvidencePreview displayMode="single" slots={[file('scene.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(screen.getByText('scene.png')).toBeTruthy();
  });

  it('renders two labelled frames for temporal evidence', () => {
    const { container } = render(<EvidencePreview displayMode="explicit-temporal" slots={[file('before.png'), file('after.png')]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('before.png')).toBeTruthy();
    expect(screen.getByText('after.png')).toBeTruthy();
  });

  it('hides source-image actions and the change-mask overlay in read-only mode', () => {
    const { container } = render(<EvidencePreview
      displayMode="explicit-temporal"
      slots={[file('before.tif'), file('after.tif')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/mask/content' }}
      readOnly
    />);

    expect(screen.queryByRole('button', { name: '更换' })).toBeNull();
    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(container.querySelector('.evidence-layer-label')).toBeNull();
  });

  it('renders an empty temporal frame when only the before image is available', () => {
    const { container } = render(<EvidencePreview displayMode="explicit-temporal" slots={[file('before.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(container.querySelector('.evidence-empty-frame')).toBeTruthy();
    expect(screen.getByText('before.png')).toBeTruthy();
  });

  it('pins a temporal annotation to its declared source image', () => {
    const { container } = render(<EvidencePreview
      displayMode="explicit-temporal"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', annotations: [{ label: 'plane 1', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const annotation = screen.getByLabelText('plane 1');
    const afterFrame = container.querySelectorAll('.evidence-image-frame')[1];
    expect(annotation.closest('.evidence-image-frame')).toBe(afterFrame);
  });

  it('does not reuse React keys for temporal annotations with the same label', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    render(<EvidencePreview
      displayMode="explicit-temporal"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', annotations: [
        { label: 'plane', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] },
        { label: 'plane', imageIndex: 1, box: [0.4, 0.5, 0.2, 0.1] },
      ] }}
    />);

    expect(consoleError).not.toHaveBeenCalledWith(expect.stringContaining('same key'));
    consoleError.mockRestore();
  });

  it('falls back to a file notice when the browser cannot decode the selected image', () => {
    const { container } = render(<EvidencePreview displayMode="single" slots={[file('scene.tif'), null]} onSelectSlot={vi.fn()} />);

    const image = container.querySelector('.evidence-image-viewport img:not(.evidence-mask)');
    expect(image).toBeTruthy();
    fireEvent.error(image!);
    expect(container.querySelector('.evidence-image-fallback')).toBeTruthy();
    expect(screen.getAllByText('scene.tif')).not.toHaveLength(0);
  });

  it('creates an object URL for each local image and releases it when the file is replaced or unmounted', async () => {
    const createObjectURL = vi.fn()
      .mockReturnValueOnce('blob:scene-one')
      .mockReturnValueOnce('blob:scene-two');
    const revokeObjectURL = vi.fn();
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL });

    const { container, rerender, unmount } = render(<EvidencePreview displayMode="single" slots={[file('one.png'), null]} onSelectSlot={vi.fn()} />);
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-one');

    rerender(<EvidencePreview displayMode="single" slots={[file('two.png'), null]} onSelectSlot={vi.fn()} />);
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-one'));
    expect(container.querySelector('.evidence-image-viewport img:not(.evidence-mask)')?.getAttribute('src')).toBe('blob:scene-two');

    unmount();
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith('blob:scene-two'));
    vi.unstubAllGlobals();
  });

  it('renders a change mask only from the controlled artifact content endpoint in the image viewport', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="http://api.example"
      presentation={{ module: 'change_detection', maskUrl: 'http://api.example/api/v1/artifacts/mask-1/content', annotations: [{ label: 'change', box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const mask = container.querySelector('.evidence-mask');
    const annotation = screen.getByLabelText('change');
    expect(mask?.getAttribute('src')).toBe('http://api.example/api/v1/artifacts/mask-1/content');
    expect(mask?.closest('.evidence-image-viewport')).toBe(annotation.closest('.evidence-image-viewport'));

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="http://api.example"
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/assets/asset-1/preview' }}
    />);
    expect(container.querySelector('.evidence-mask')).toBeNull();
  });

  it('does not render Base64 or non-controlled server paths as a mask', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'data:image/png;base64,private-mask' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: 'file:///C:/models/mask.png' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText(/private-mask/)).toBeNull();
  });

  it('rejects a controlled-looking absolute URL from an origin other than the configured API', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="https://api.trusted.test"
      presentation={{ module: 'change_detection', maskUrl: 'https://evil.test/api/v1/artifacts/mask-1/content' }}
    />);

    expect(container.querySelector('.evidence-mask')).toBeNull();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      apiBaseUrl="https://api.trusted.test"
      presentation={{ module: 'change_detection', maskUrl: 'https://api.trusted.test/api/v1/artifacts/mask-1/content' }}
    />);
    expect(container.querySelector('.evidence-mask')?.getAttribute('src')).toBe('https://api.trusted.test/api/v1/artifacts/mask-1/content');
  });

  it('resolves relative asset and artifact images against a cross-origin API base URL', () => {
    render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/asset-1/preview', null]}
      apiBaseUrl="http://127.0.0.1:8000"
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/artifact-1/content' }}
    />);

    expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src')).toBe(
      'http://127.0.0.1:8000/api/v1/assets/asset-1/preview',
    );
    expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src')).toBe(
      'http://127.0.0.1:8000/api/v1/artifacts/artifact-1/content',
    );
  });

  it('loads protected asset and artifact images with the development session header', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, status: 200, blob: vi.fn().mockResolvedValue(new Blob(['image'])) });
    const createObjectURL = vi.fn()
      .mockReturnValueOnce('blob:authenticated-input')
      .mockReturnValueOnce('blob:authenticated-result');
    class TestURL extends URL {
      static createObjectURL = createObjectURL;
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('fetch', fetchMock);
    vi.stubGlobal('URL', TestURL);

    render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/asset-1/preview', null]}
      apiBaseUrl="http://api.test"
      developmentSessionId="development-session"
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/result-1/content' }}
    />);

    await waitFor(() => expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src')).toBe('blob:authenticated-input'));
    await waitFor(() => expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src')).toBe('blob:authenticated-result'));
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual(expect.arrayContaining([
      'http://api.test/api/v1/assets/asset-1/preview',
      'http://api.test/api/v1/artifacts/result-1/content',
    ]));
    for (const [, init] of fetchMock.mock.calls) {
      expect(init).toEqual(expect.objectContaining({ credentials: 'include', headers: { 'X-Session-ID': 'development-session' } }));
    }
    vi.unstubAllGlobals();
  });

  it('uses an authorized uploaded asset preview before creating a local object URL', () => {
    const createObjectURL = vi.fn();
    class TestURL extends URL {
      static createObjectURL = createObjectURL;
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);

    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['https://api.trusted.test/api/v1/assets/asset-1/preview', null]}
      apiBaseUrl="https://api.trusted.test"
      onSelectSlot={vi.fn()}
    />);

    expect(createObjectURL).not.toHaveBeenCalled();
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).toBe('https://api.trusted.test/api/v1/assets/asset-1/preview');

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['https://api.trusted.test/api/v1/artifacts/mask-1/content', null]}
      apiBaseUrl="https://api.trusted.test"
      onSelectSlot={vi.fn()}
    />);
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).not.toBe('https://api.trusted.test/api/v1/artifacts/mask-1/content');
    vi.unstubAllGlobals();
  });

  it('rejects the asset content endpoint because uploads only expose the preview URL', () => {
    const { container } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/asset-1/content', null]}
      onSelectSlot={vi.fn()}
    />);

    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).not.toBe('/api/v1/assets/asset-1/content');
  });

  it('renders semantic segmentation input and controlled output as peer figures without an overlay', () => {
    const { container } = render(<EvidencePreview
      displayMode="single"
      slots={[file('landscape-200x100.png'), null]}
      assetPreviews={['/api/v1/assets/landscape/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', summary: '建筑与道路分割完成', resultImageUrl: '/api/v1/artifacts/segment-1/content', annotations: [{ label: 'landscape', box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    const frames = container.querySelectorAll('.evidence-preview-images > .evidence-image-frame');
    const input = screen.getByRole('img', { name: '输入影像' });
    const output = screen.getByRole('img', { name: '语义分割结果' });
    expect(frames).toHaveLength(2);
    expect(input.getAttribute('src')).toBe('/api/v1/assets/landscape/preview');
    expect(output.getAttribute('src')).toBe('/api/v1/artifacts/segment-1/content');
    expect(input.closest('.evidence-image-frame')).toBe(frames[0]);
    expect(output.closest('.evidence-image-frame')).toBe(frames[1]);
    expect(frames[0].querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByLabelText('landscape')).toBeNull();
    expect(screen.getByText('模型输出')).toBeTruthy();
  });

  it.each([
    ['visual_grounding', '视觉定位结果', '/api/v1/artifacts/grounding/content'],
    ['object_counting', '目标计数结果', '/api/v1/artifacts/counting/content'],
  ] as const)('renders the backend %s overlay beside the unchanged input', (module, resultLabel, resultImageUrl) => {
    const { container } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/scene/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{
        module,
        resultImageUrl,
        annotations: [{ label: 'browser-box-must-not-render', box: [0.1, 0.2, 0.3, 0.4] }],
        maskUrl: '/api/v1/artifacts/browser-mask-must-not-render/content',
      }}
    />);

    expect(container.querySelectorAll('.evidence-preview-images > .evidence-image-frame')).toHaveLength(2);
    expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src')).toBe('/api/v1/assets/scene/preview');
    expect(screen.getByRole('img', { name: resultLabel }).getAttribute('src')).toBe(resultImageUrl);
    expect(screen.queryByLabelText('browser-box-must-not-render')).toBeNull();
    expect(container.querySelector('.evidence-mask')).toBeNull();
  });

  it('opens each successful source preview with the matching URL and restores focus after Escape', () => {
    render(<EvidencePreview
      displayMode="explicit-temporal"
      slots={[file('before.png'), file('after.png')]}
      assetPreviews={['/api/v1/assets/before/preview', '/api/v1/assets/after/preview']}
      onSelectSlot={vi.fn()}
    />);

    fireEvent.load(screen.getByRole('img', { name: '前时相输入影像' }));
    fireEvent.load(screen.getByRole('img', { name: '后时相输入影像' }));
    const beforeTrigger = screen.getByRole('button', { name: '放大前时相' });
    const afterTrigger = screen.getByRole('button', { name: '放大后时相' });
    fireEvent.click(beforeTrigger);
    expect(screen.getByRole('dialog', { name: '前时相' }).querySelector('img')?.getAttribute('src')).toBe('/api/v1/assets/before/preview');
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(beforeTrigger);

    fireEvent.click(afterTrigger);
    expect(screen.getByRole('dialog', { name: '后时相' }).querySelector('img')?.getAttribute('src')).toBe('/api/v1/assets/after/preview');
    fireEvent.click(screen.getByRole('button', { name: '关闭后时相预览' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(afterTrigger);
  });

  it('opens the controlled semantic result and restores focus after backdrop closure', () => {
    render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/scene/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment/content' }}
    />);

    fireEvent.load(screen.getByRole('img', { name: '语义分割结果' }));
    const trigger = screen.getByRole('button', { name: '放大语义分割结果' });
    fireEvent.click(trigger);
    const dialog = screen.getByRole('dialog', { name: '语义分割结果' });
    expect(dialog.querySelector('img')?.getAttribute('src')).toBe('/api/v1/artifacts/segment/content');
    fireEvent.click(dialog);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('does not offer enlargement for rejected URLs or images that fail to load', () => {
    const { rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['file:///C:/private/scene.png', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: 'https://evil.test/api/v1/artifacts/segment/content' }}
    />);

    expect(screen.queryByRole('button', { name: '放大语义分割结果' })).toBeNull();
    const source = screen.getByRole('img', { name: '输入影像' });
    fireEvent.error(source);
    expect(screen.queryByRole('button', { name: '放大输入影像' })).toBeNull();
    expect(screen.queryByRole('dialog')).toBeNull();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/scene/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment/content' }}
    />);
    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.queryByRole('button', { name: '放大语义分割结果' })).toBeNull();
  });

  it('only offers source enlargement after the current URL loads successfully', () => {
    const props = {
      displayMode: 'single' as const,
      slots: [file('scene.tif'), null] as [File | null, File | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview
      {...props}
      assetPreviews={['/api/v1/assets/scene-one/preview', null]}
    />);

    expect(screen.queryByRole('button', { name: '放大输入影像' })).toBeNull();
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    expect(screen.getByRole('button', { name: '放大输入影像' })).toBeTruthy();
    fireEvent.error(screen.getByRole('img', { name: '输入影像输入影像' }));
    expect(screen.queryByRole('button', { name: '放大输入影像' })).toBeNull();

    rerender(<EvidencePreview
      {...props}
      assetPreviews={['/api/v1/assets/scene-two/preview', null]}
    />);
    expect(screen.queryByRole('button', { name: '放大输入影像' })).toBeNull();
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    expect(screen.getByRole('button', { name: '放大输入影像' })).toBeTruthy();
  });

  it('only offers semantic-output enlargement after the current URL loads successfully', () => {
    const props = {
      displayMode: 'single' as const,
      slots: [file('scene.png'), null] as [File | null, File | null],
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment-one/content' }}
    />);

    expect(screen.queryByRole('button', { name: '放大语义分割结果' })).toBeNull();
    fireEvent.load(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.getByRole('button', { name: '放大语义分割结果' })).toBeTruthy();
    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.queryByRole('button', { name: '放大语义分割结果' })).toBeNull();

    rerender(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment-two/content' }}
    />);
    expect(screen.queryByRole('button', { name: '放大语义分割结果' })).toBeNull();
    fireEvent.load(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.getByRole('button', { name: '放大语义分割结果' })).toBeTruthy();
  });

  it('closes an open preview before a replaced local object URL is revoked', async () => {
    const createObjectURL = vi.fn().mockReturnValueOnce('blob:old').mockReturnValueOnce('blob:new');
    const revokeObjectURL = vi.fn();
    class TestURL extends URL {
      static createObjectURL = createObjectURL;
      static revokeObjectURL = revokeObjectURL;
    }
    vi.stubGlobal('URL', TestURL);
    const props = { displayMode: 'single' as const, onSelectSlot: vi.fn() };
    const { rerender } = render(<EvidencePreview {...props} slots={[file('old.png'), null]} />);

    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));
    expect(screen.getByRole('dialog', { name: '输入影像' }).querySelector('img')?.getAttribute('src')).toBe('blob:old');
    rerender(<EvidencePreview {...props} slots={[file('new.png'), null]} />);

    expect(screen.queryByRole('dialog')).toBeNull();
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith('blob:old'));
    vi.unstubAllGlobals();
  });

  it('closes an open preview when the slot identity changes despite an unchanged source URL', () => {
    const props = {
      displayMode: 'single' as const,
      assetPreviews: ['/api/v1/assets/shared/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview {...props} slots={[file('first.png'), null]} />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} slots={[file('second.png'), null]} />);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('keeps an open preview across equivalent controlled-asset File wrappers', () => {
    const props = {
      displayMode: 'single' as const,
      assetPreviews: ['/api/v1/assets/shared/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const controlledFile = () => new File([], 'asset-shared', { type: 'image/*', lastModified: 1234 });
    const { rerender } = render(<EvidencePreview {...props} slots={[controlledFile(), null]} />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} slots={[controlledFile(), null]} />);
    expect(screen.getByRole('dialog', { name: '输入影像' })).toBeTruthy();
  });

  it('closes an open preview on meaningful presentation changes but not equivalent object rerenders', () => {
    const slots: [File | null, File | null] = [file('scene.png'), null];
    const props = {
      displayMode: 'single' as const,
      slots,
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const firstPresentation = { module: 'object_counting' as const, status: 'running', summary: 'counting', annotations: [{ label: 'plane', imageIndex: 0, box: [0.1, 0.2, 0.3, 0.4] as [number, number, number, number] }] };
    const { rerender } = render(<EvidencePreview {...props} presentation={firstPresentation} />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} presentation={{ ...firstPresentation, annotations: firstPresentation.annotations.map((annotation) => ({ ...annotation })) }} />);
    expect(screen.getByRole('dialog', { name: '输入影像' })).toBeTruthy();

    rerender(<EvidencePreview {...props} presentation={{ ...firstPresentation, status: 'completed', annotations: [{ ...firstPresentation.annotations[0], label: 'ship' }] }} />);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it.each([
    ['text', { text: 'first answer' }, { text: 'updated answer' }],
    ['metrics', { metrics: [{ label: '目标数量', value: 1 }] }, { metrics: [{ label: '目标数量', value: 2 }] }],
  ])('closes an open preview when presentation %s changes under the same source URL', (_field, initial, changed) => {
    const slots: [File | null, File | null] = [file('scene.png'), null];
    const props = {
      displayMode: 'single' as const,
      slots,
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview {...props} presentation={{ module: 'object_counting', ...initial }} />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} presentation={{ module: 'object_counting', ...changed }} />);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('keeps an open preview across equivalent deep presentation objects with reordered source properties', () => {
    const slots: [File | null, File | null] = [file('scene.png'), null];
    const props = {
      displayMode: 'single' as const,
      slots,
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const first = {
      module: 'object_counting' as const,
      text: 'answer',
      metrics: [{ label: 'count', value: 2 }],
      topK: [{ label: 'plane', confidence: 0.9 }],
      classStatistics: [{ label: 'building', pixels: 10, ratio: 0.5 }],
      refusal: false,
      artifacts: [{ artifact_id: 'artifact-1', kind: 'boxes', media_type: 'application/json', width: 100, height: 200 }],
      inferenceTimeMs: 12,
    };
    const { rerender } = render(<EvidencePreview {...props} presentation={first} />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} presentation={{
      artifacts: [{ height: 200, width: 100, media_type: 'application/json', kind: 'boxes', artifact_id: 'artifact-1' }],
      refusal: false,
      classStatistics: [{ ratio: 0.5, pixels: 10, label: 'building' }],
      topK: [{ confidence: 0.9, label: 'plane' }],
      metrics: [{ value: 2, label: 'count' }],
      inferenceTimeMs: 12,
      text: 'answer',
      module: 'object_counting',
    }} />);
    expect(screen.getByRole('dialog', { name: '输入影像' })).toBeTruthy();
  });

  it('closes an open preview when display mode changes despite an unchanged source URL', () => {
    const slots: [File | null, File | null] = [file('scene.png'), null];
    const props = {
      slots,
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview {...props} displayMode="single" />);
    fireEvent.load(screen.getByRole('img', { name: '输入影像输入影像' }));
    fireEvent.click(screen.getByRole('button', { name: '放大输入影像' }));

    rerender(<EvidencePreview {...props} displayMode="generic" />);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('limits a semantic comparison to one source even if generic evidence contains two images', () => {
    const { container } = render(<EvidencePreview
      displayMode="generic"
      slots={[file('first.png'), file('second.png')]}
      assetPreviews={['/api/v1/assets/first/preview', '/api/v1/assets/second/preview']}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment/content' }}
    />);

    expect(container.querySelectorAll('.evidence-preview-images > .evidence-image-frame')).toHaveLength(2);
    expect(screen.getByRole('img', { name: '输入影像' }).getAttribute('src')).toBe('/api/v1/assets/first/preview');
    expect(container.textContent).not.toContain('second.png');
  });

  it('shows an honest semantic output fallback for an unusable artifact URL', () => {
    const { container } = render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/scene/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', status: 'failed', resultImageUrl: 'file:///C:/private/segment.png' }}
    />);

    expect(container.querySelectorAll('.evidence-preview-images > .evidence-image-frame')).toHaveLength(2);
    expect(screen.queryByRole('img', { name: '语义分割结果' })).toBeNull();
    expect(screen.getByText('语义分割未生成可用结果')).toBeTruthy();
    expect(container.querySelector('.evidence-mask')).toBeNull();
  });

  it('resets a failed semantic output when its controlled artifact URL changes', () => {
    const props = {
      displayMode: 'single' as const,
      slots: [file('scene.png'), null] as [File | null, File | null],
      assetPreviews: ['/api/v1/assets/scene/preview', null] as [string | null, string | null],
      onSelectSlot: vi.fn(),
    };
    const { rerender } = render(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment-bad/content' }}
    />);

    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.queryByRole('img', { name: '语义分割结果' })).toBeNull();
    expect(screen.getByText('语义分割结果加载失败')).toBeTruthy();

    rerender(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment-good/content' }}
    />);
    expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src')).toBe('/api/v1/artifacts/segment-good/content');
    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.getByText('语义分割结果加载失败')).toBeTruthy();

    rerender(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: 'file:///C:/private/segment.png' }}
    />);
    expect(screen.queryByRole('img', { name: '语义分割结果' })).toBeNull();
    expect(screen.getByText('暂无可用的语义分割结果')).toBeTruthy();

    rerender(<EvidencePreview
      {...props}
      presentation={{ module: 'semantic_segmentation' }}
    />);
    expect(screen.queryByRole('img', { name: '语义分割结果' })).toBeNull();
    expect(screen.getByText('暂无可用的语义分割结果')).toBeTruthy();
  });

  it('replaces a semantic output that fails to load with a clear failure notice', () => {
    render(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      assetPreviews={['/api/v1/assets/scene/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'semantic_segmentation', resultImageUrl: '/api/v1/artifacts/segment-1/content' }}
    />);

    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    expect(screen.queryByRole('img', { name: '语义分割结果' })).toBeNull();
    expect(screen.getByText('语义分割结果加载失败')).toBeTruthy();
  });

  it('keeps non-semantic overlays in their shared cover stage and labels them by module', () => {
    const { container, rerender } = render(<EvidencePreview
      displayMode="single"
      slots={[file('portrait-100x200.png'), null]}
      assetPreviews={['/api/v1/assets/portrait/preview', null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/change-1/content', annotations: [{ label: 'portrait', point: [0.5, 0.5] }] }}
    />);

    const stage = container.querySelector('.evidence-image-stage[data-image-fit="cover"]');
    expect(stage?.querySelector('.evidence-source-image')).toBeTruthy();
    expect(stage?.querySelector('.evidence-mask')).toBeTruthy();
    expect(stage?.querySelector('.evidence-annotation-point')).toBeTruthy();
    expect(screen.getByText('变化检测掩膜')).toBeTruthy();

    rerender(<EvidencePreview
      displayMode="single"
      slots={[file('scene.png'), null]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'object_counting', maskUrl: '/api/v1/artifacts/analysis-1/content' }}
    />);
    expect(container.querySelector('.evidence-mask')).toBeNull();
    expect(screen.queryByText('分析掩膜')).toBeNull();
  });

  it('shows one generic frame without describing one automatic upload as temporal', () => {
    const { container } = render(<EvidencePreview displayMode="generic" slots={[file('scene.png'), null]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(screen.getByText('scene.png')).toBeTruthy();
    expect(container.textContent).not.toContain('双时相');
  });

  it('shows exactly two numbered generic frames for two automatic uploads', () => {
    const { container } = render(<EvidencePreview displayMode="generic" slots={[file('one.png'), file('two.png')]} onSelectSlot={vi.fn()} />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(2);
    expect(screen.getByText('输入影像 1')).toBeTruthy();
    expect(screen.getByText('输入影像 2')).toBeTruthy();
    expect(container.textContent).not.toContain('双时相');
  });

  it('places an automatic change mask on the second generic source slot', () => {
    const { container } = render(<EvidencePreview
      displayMode="generic"
      slots={[file('before.png'), file('after.png')]}
      onSelectSlot={vi.fn()}
      presentation={{ module: 'change_detection', maskUrl: '/api/v1/artifacts/change-mask/content' }}
    />);

    const frames = container.querySelectorAll('.evidence-image-frame');
    expect(container.querySelector('.evidence-mask')?.closest('.evidence-image-frame')).toBe(frames[1]);
  });

  it('keeps a generic second-slot image and its original annotation index', () => {
    const onSelectSlot = vi.fn();
    const onRemoveSlot = vi.fn();
    const { container } = render(<EvidencePreview
      displayMode="generic"
      slots={[null, file('slot-two.png')]}
      assetPreviews={[null, '/api/v1/assets/slot-two/preview']}
      onSelectSlot={onSelectSlot}
      onRemoveSlot={onRemoveSlot}
      presentation={{ module: 'change_detection', annotations: [{ label: 'slot two target', imageIndex: 1, box: [0.1, 0.2, 0.3, 0.4] }] }}
    />);

    expect(container.querySelectorAll('.evidence-image-frame')).toHaveLength(1);
    expect(container.querySelector('.evidence-preview-header strong')?.textContent).toBe('输入影像');
    expect(screen.getByText('slot-two.png')).toBeTruthy();
    expect(container.querySelector('.evidence-source-image')?.getAttribute('src')).toBe('/api/v1/assets/slot-two/preview');
    expect(screen.getByLabelText('slot two target').closest('.evidence-image-frame')).toBe(container.querySelector('.evidence-image-frame'));
    fireEvent.click(screen.getByRole('button', { name: '更换' }));
    fireEvent.click(screen.getByRole('button', { name: '移除输入影像' }));
    expect(onSelectSlot).toHaveBeenCalledWith(1);
    expect(onRemoveSlot).toHaveBeenCalledWith(1);
  });
});
