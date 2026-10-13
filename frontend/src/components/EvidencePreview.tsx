import { useCallback, useEffect, useRef, useState } from 'react';
import { localAssets } from '../assets';
import { controlledApiImageUrl } from '../lib/controlled-api-image-url';
import type { ResultAnnotation, ResultPresentation } from '../lib/result-presentation';
import { useProtectedImageSource } from '../lib/use-protected-image-source';
import { ImageLightbox } from './ImageLightbox';

export type EvidenceSlots = [File | null, File | null];
export type EvidenceDisplayMode = 'single' | 'generic' | 'explicit-temporal';

const fileIdentityIds = new WeakMap<File, number>();
let nextFileIdentityId = 1;

function fileSignature(file: File | null, controlledPreview: string | null | undefined): string | null {
  if (!file) return null;
  const metadata = `${file.name}:${file.size}:${file.type}:${file.lastModified}`;
  if (controlledPreview) return metadata;
  let identity = fileIdentityIds.get(file);
  if (!identity) {
    identity = nextFileIdentityId;
    nextFileIdentityId += 1;
    fileIdentityIds.set(file, identity);
  }
  return `${identity}:${metadata}`;
}

function previewContextSignature(
  displayMode: EvidenceDisplayMode,
  slots: EvidenceSlots,
  assetPreviews: [string | null, string | null] | undefined,
  presentation: ResultPresentation | null | undefined,
): string {
  return JSON.stringify({
    displayMode,
    slots: slots.map((file, index) => fileSignature(file, assetPreviews?.[index])),
    assetPreviews: assetPreviews ?? [null, null],
    presentation: presentation ? {
      module: presentation.module,
      status: presentation.status ?? null,
      summary: presentation.summary ?? null,
      text: presentation.text ?? null,
      maskUrl: presentation.maskUrl ?? null,
      resultImageUrl: presentation.resultImageUrl ?? null,
      metrics: (presentation.metrics ?? []).map((metric) => ({ label: metric.label, value: metric.value })),
      annotations: (presentation.annotations ?? []).map((annotation) => ({
        label: annotation.label,
        imageIndex: annotation.imageIndex ?? null,
        box: annotation.box ?? null,
        point: annotation.point ?? null,
      })),
      topK: (presentation.topK ?? []).map((item) => ({ label: item.label, confidence: item.confidence ?? null })),
      classStatistics: (presentation.classStatistics ?? []).map((item) => ({
        label: item.label,
        pixels: item.pixels ?? null,
        ratio: item.ratio ?? null,
      })),
      refusal: presentation.refusal ?? null,
      artifacts: (presentation.artifacts ?? []).map((artifact) => ({
        artifactId: artifact.artifact_id,
        kind: artifact.kind,
        downloadUrl: artifact.download_url ?? null,
        mediaType: artifact.media_type ?? null,
        width: artifact.width ?? null,
        height: artifact.height ?? null,
      })),
      inferenceTimeMs: presentation.inferenceTimeMs ?? null,
    } : null,
  });
}

interface EvidencePreviewProps {
  displayMode: EvidenceDisplayMode;
  slots: EvidenceSlots;
  /** Authorized asset content URLs returned after upload; they replace local blobs when available. */
  assetPreviews?: [string | null, string | null];
  /** The configured API origin allowed to serve absolute asset/artifact URLs. */
  apiBaseUrl?: string;
  /** Optional development-only Header session used to fetch protected images as Blob URLs. */
  developmentSessionId?: string;
  presentation?: ResultPresentation | null;
  /** Completed tasks are evidence-only and cannot be edited from the preview. */
  readOnly?: boolean;
  onSelectSlot: (index: 0 | 1) => void;
  onRemoveSlot?: (index: 0 | 1) => void;
}

function AnnotationLayer({ annotation }: { annotation: ResultAnnotation }) {
  if (annotation.box) {
    const [x, y, width, height] = annotation.box;
    return <span className="evidence-annotation-box" aria-label={annotation.label} style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${width * 100}%`, height: `${height * 100}%` }} />;
  }
  if (annotation.point) {
    const [x, y] = annotation.point;
    return <span className="evidence-annotation-point" aria-label={annotation.label} style={{ left: `${x * 100}%`, top: `${y * 100}%` }} />;
  }
  return null;
}

function ImageFrame({
  file,
  label,
  sourceUrl,
  annotations,
  maskUrl,
  maskAlt,
  imageAlt,
  onOpenPreview,
  onPreviewUnavailable,
  activePreviewSrc,
  developmentSessionId,
  apiBaseUrl,
  onSelect,
  onRemove,
  readOnly = false,
}: {
  file: File;
  label: string;
  sourceUrl?: string;
  annotations: ResultAnnotation[];
  maskUrl?: string;
  maskAlt: string;
  imageAlt?: string;
  onOpenPreview: (src: string, title: string) => void;
  onPreviewUnavailable: (src: string) => void;
  activePreviewSrc?: string;
  developmentSessionId?: string;
  apiBaseUrl?: string;
  onSelect: () => void;
  onRemove?: () => void;
  readOnly?: boolean;
}) {
  const [localUrl, setLocalUrl] = useState('');
  const [previewFailed, setPreviewFailed] = useState(false);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const activePreviewSrcRef = useRef(activePreviewSrc);
  activePreviewSrcRef.current = activePreviewSrc;
  const protectedSource = useProtectedImageSource(sourceUrl, developmentSessionId, apiBaseUrl);
  const protectedMask = useProtectedImageSource(maskUrl, developmentSessionId, apiBaseUrl);

  useEffect(() => {
    setPreviewFailed(false);
    if (sourceUrl) {
      setLocalUrl('');
      return undefined;
    }
    if (typeof URL.createObjectURL !== 'function') return undefined;
    const nextUrl = URL.createObjectURL(file);
    setLocalUrl(nextUrl);
    return () => {
      onPreviewUnavailable(nextUrl);
      if (activePreviewSrcRef.current === nextUrl) queueMicrotask(() => URL.revokeObjectURL(nextUrl));
      else URL.revokeObjectURL(nextUrl);
    };
  }, [file, sourceUrl, onPreviewUnavailable]);

  const displayUrl = sourceUrl ? protectedSource.src : localUrl;

  useEffect(() => {
    setLoadedSrc(null);
    if (!displayUrl) return undefined;
    return () => onPreviewUnavailable(displayUrl);
  }, [displayUrl, onPreviewUnavailable]);

  return <figure className="evidence-image-frame">
    <div className="evidence-image-viewport">
      <div className="evidence-image-stage" data-image-fit="cover">
        {displayUrl && !previewFailed ? <><img className="evidence-source-image" src={displayUrl} alt={imageAlt ?? `${label}输入影像`} onLoad={() => setLoadedSrc(displayUrl)} onError={() => { setLoadedSrc(null); setPreviewFailed(true); onPreviewUnavailable(displayUrl); }} />{loadedSrc === displayUrl ? <button type="button" className="evidence-zoom-trigger" aria-label={`放大${label}`} onClick={(event) => { event.currentTarget.focus(); onOpenPreview(displayUrl, label); }} /> : null}</> : <div className="evidence-image-fallback"><span>{protectedSource.loading ? '正在加载受保护影像…' : '当前浏览器无法直接预览此文件'}</span><small>{file.name}</small></div>}
        {protectedMask.src ? <img className="evidence-mask" src={protectedMask.src} alt={maskAlt} /> : null}
        {annotations.map((annotation, index) => <AnnotationLayer key={`${annotation.label}-${index}`} annotation={annotation} />)}
      </div>
    </div>
    <figcaption><b>{label}</b><span>{file.name}</span>{!readOnly ? <div className="evidence-frame-actions"><button type="button" onClick={onSelect}>更换</button>{onRemove ? <button type="button" onClick={onRemove} aria-label={`移除${label}`}>移除</button> : null}</div> : null}</figcaption>
  </figure>;
}

function EmptyFrame({ label, onSelect }: { label: string; onSelect: () => void }) {
  return <figure className="evidence-image-frame evidence-empty-frame">
    <button type="button" className="evidence-empty-action" onClick={onSelect} aria-label={`上传${label}`}>
      <img className="drop-zone-target" src={localAssets.uploadIcon} alt="" />
      <b>{label}</b><span>待上传</span><em>选择文件</em>
    </button>
  </figure>;
}

export function EvidencePreview({ displayMode, slots, assetPreviews, apiBaseUrl, developmentSessionId, presentation, readOnly = false, onSelectSlot, onRemoveSlot }: EvidencePreviewProps) {
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);
  const contextSignature = previewContextSignature(displayMode, slots, assetPreviews, presentation);
  const temporal = displayMode === 'explicit-temporal';
  const changeDetection = presentation?.module === 'change_detection';
  const resultModule = presentation?.module === 'semantic_segmentation'
    ? 'semantic_segmentation'
    : presentation?.resultImageUrl && (presentation.module === 'visual_grounding' || presentation.module === 'object_counting')
      ? presentation.module
      : null;
  const maskUrl = changeDetection && !readOnly ? artifactContentUrl(presentation?.maskUrl, apiBaseUrl) : undefined;
  const resultImageUrl = resultModule ? artifactContentUrl(presentation?.resultImageUrl, apiBaseUrl) : undefined;
  const populatedSlots = ([0, 1] as const).filter((index) => slots[index] !== null);
  const sourceSlots: Array<[File | null, string, 0 | 1]> = temporal
    ? [[slots[0], '前时相', 0], [slots[1], '后时相', 1]]
    : displayMode === 'generic'
      ? populatedSlots.length === 2
        ? populatedSlots.map((index, position) => [slots[index], `输入影像 ${position + 1}`, index])
        : [[slots[populatedSlots[0] ?? 0], '输入影像', populatedSlots[0] ?? 0]]
      : [[slots[populatedSlots[0] ?? 0], '输入影像', populatedSlots[0] ?? 0]];
  const visibleSlots = resultModule ? sourceSlots.slice(0, 1) : sourceSlots;
  const maskImageIndex = presentation?.module === 'change_detection' && visibleSlots.some(([, , index]) => index === 1)
    ? 1
    : visibleSlots[0][2];
  const closeIfUnavailable = useCallback((src: string) => setLightbox((current) => current?.src === src ? null : current), []);

  useEffect(() => setLightbox(null), [contextSignature]);

  return <section className={`evidence-preview evidence-preview--${resultModule ? 'comparison' : visibleSlots.length === 2 ? 'dual' : 'single'}`} aria-label="输入影像预览">
    <header className="evidence-preview-header">
      <div><small>已加载证据</small><strong>{temporal ? '双时相输入影像' : '输入影像'}</strong></div>
    </header>
    <div className="evidence-preview-images">
      {visibleSlots.map(([file, label, index]) => file ? <ImageFrame
        key={index}
        file={file}
        label={label}
        sourceUrl={assetPreviewUrl(assetPreviews?.[index] ?? undefined, apiBaseUrl)}
        annotations={changeDetection ? (presentation?.annotations ?? []).filter((annotation) => (annotation.imageIndex ?? (temporal ? -1 : visibleSlots[0][2])) === index) : []}
        maskUrl={changeDetection && maskUrl && index === maskImageIndex ? maskUrl : undefined}
        maskAlt="变化检测掩膜"
        imageAlt={resultModule ? '输入影像' : undefined}
        onOpenPreview={(src, title) => setLightbox({ src, title })}
        onPreviewUnavailable={closeIfUnavailable}
        activePreviewSrc={lightbox?.src}
        developmentSessionId={developmentSessionId}
        apiBaseUrl={apiBaseUrl}
        onSelect={() => onSelectSlot(index)}
        onRemove={onRemoveSlot ? () => onRemoveSlot(index) : undefined}
        readOnly={readOnly}
      /> : <EmptyFrame key={index} label={label} onSelect={() => onSelectSlot(index)} />)}
      {resultModule ? <ResultOutputFrame module={resultModule} url={resultImageUrl} developmentSessionId={developmentSessionId} apiBaseUrl={apiBaseUrl} status={presentation?.status} summary={presentation?.summary} onOpenPreview={(src, title) => setLightbox({ src, title })} onPreviewUnavailable={closeIfUnavailable} /> : null}
    </div>
    {changeDetection && maskUrl && <p className="evidence-layer-label">变化检测掩膜</p>}
    {lightbox ? <ImageLightbox {...lightbox} onClose={() => setLightbox(null)} /> : null}
  </section>;
}

function ResultOutputFrame({ module, url, developmentSessionId, apiBaseUrl, status, summary, onOpenPreview, onPreviewUnavailable }: { module: 'semantic_segmentation' | 'visual_grounding' | 'object_counting'; url?: string; developmentSessionId?: string; apiBaseUrl?: string; status?: string; summary?: string; onOpenPreview: (src: string, title: string) => void; onPreviewUnavailable: (src: string) => void }) {
  const [outputFailed, setOutputFailed] = useState(false);
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null);
  const protectedOutput = useProtectedImageSource(url, developmentSessionId, apiBaseUrl);
  const displayUrl = protectedOutput.src;
  const resultTitle = module === 'semantic_segmentation'
    ? '语义分割结果'
    : module === 'visual_grounding'
      ? '视觉定位结果'
      : '目标计数结果';

  useEffect(() => {
    setOutputFailed(false);
    setLoadedSrc(null);
    if (!displayUrl) return undefined;
    return () => onPreviewUnavailable(displayUrl);
  }, [displayUrl, onPreviewUnavailable]);

  const fallback = outputFailed
    ? `${resultTitle}加载失败`
    : status === 'failed'
      ? `${resultTitle.replace('结果', '')}未生成可用结果`
      : `暂无可用的${resultTitle}`;

  return <figure className="evidence-image-frame evidence-result-frame">
    <div className="evidence-image-viewport">
      <div className="evidence-image-stage" data-image-fit="contain">
        {displayUrl && !outputFailed
          ? <><img className="evidence-result-image" src={displayUrl} alt={resultTitle} onLoad={() => setLoadedSrc(displayUrl)} onError={() => { setLoadedSrc(null); setOutputFailed(true); onPreviewUnavailable(displayUrl); }} />{loadedSrc === displayUrl ? <button type="button" className="evidence-zoom-trigger" aria-label={`放大${resultTitle}`} onClick={(event) => { event.currentTarget.focus(); onOpenPreview(displayUrl, resultTitle); }} /> : null}</>
          : <div className="evidence-image-fallback evidence-result-fallback"><span>{protectedOutput.loading ? '正在加载结果影像…' : fallback}</span></div>}
      </div>
    </div>
    <figcaption><b>模型输出</b><span>{summary || resultTitle}</span></figcaption>
  </figure>;
}

function assetPreviewUrl(value: string | undefined, apiBaseUrl: string | undefined): string | undefined {
  return controlledApiImageUrl(value, apiBaseUrl, 'asset-preview');
}

function artifactContentUrl(value: string | undefined, apiBaseUrl: string | undefined): string | undefined {
  return controlledApiImageUrl(value, apiBaseUrl, 'artifact-content');
}
