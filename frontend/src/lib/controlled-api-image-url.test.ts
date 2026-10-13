import { describe, expect, it } from 'vitest';

import { controlledApiImageUrl } from './controlled-api-image-url';

describe('controlledApiImageUrl', () => {
  it('resolves a relative protected image against a cross-origin API base', () => {
    expect(
      controlledApiImageUrl(
        '/api/v1/assets/asset-1/preview',
        'http://api.example:8000',
        'asset-preview',
      ),
    ).toBe('http://api.example:8000/api/v1/assets/asset-1/preview');
  });

  it('keeps a relative URL when the API and page share an origin', () => {
    expect(
      controlledApiImageUrl('/api/v1/artifacts/result-1/content', '', 'artifact-content'),
    ).toBe('/api/v1/artifacts/result-1/content');
  });

  it.each([
    ['https://evil.example/api/v1/assets/asset-1/preview', 'asset-preview'],
    ['//evil.example/api/v1/assets/asset-1/preview', 'asset-preview'],
    ['/\\evil.example/api/v1/assets/asset-1/preview', 'asset-preview'],
    ['/api/v1/assets/asset-1/preview?token=secret', 'asset-preview'],
    ['/api/v1/assets/asset-1/preview#fragment', 'asset-preview'],
    ['/api/v1/assets/asset-1/content', 'asset-preview'],
    ['/api/v1/artifacts/result-1/content', 'asset-preview'],
    ['data:image/png;base64,AAAA', 'either'],
  ] as const)('rejects an untrusted or mismatched URL: %s', (value, kind) => {
    expect(controlledApiImageUrl(value, 'http://api.example:8000', kind)).toBeUndefined();
  });
});
