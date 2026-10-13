import type { ModuleName } from './module-contract';
import { controlledApiImageUrl } from './controlled-api-image-url';

export interface ResultMetric {
  label: string;
  value: string | number;
}

export interface ResultAnnotation {
  label: string;
  /** Zero-based index of the evidence image that owns the annotation. */
  imageIndex?: number;
  /** Normalized x, y, width and height values. */
  box?: [number, number, number, number];
  /** Normalized x and y values. */
  point?: [number, number];
}

export interface ResultArtifact {
  artifact_id: string;
  kind: string;
  /** Session-protected URL supplied by the v1 ArtifactResponse. */
  download_url?: string;
  media_type?: string;
  width?: number;
  height?: number;
}

/** One browser-safe, normalized Worker result from the v1 task snapshot. */
export interface ModuleResult {
  module_name: ModuleName;
  status: string;
  summary: string;
  data: Record<string, unknown>;
  artifacts: ResultArtifact[];
  step_id?: string;
  schema_version?: string;
}

export interface TopKItem {
  label: string;
  confidence?: number;
}

export interface ClassStatistic {
  label: string;
  pixels?: number;
  ratio?: number;
  [key: string]: unknown;
}

/** Display-only model result contract shared by all eight modules. */
export interface ResultPresentation {
  module: ModuleName;
  status?: string;
  summary?: string;
  text?: string;
  maskUrl?: string;
  /** Backend-rendered visualization; the browser must not recreate it. */
  resultImageUrl?: string;
  metrics?: ResultMetric[];
  annotations?: ResultAnnotation[];
  topK?: TopKItem[];
  classStatistics?: ClassStatistic[];
  refusal?: boolean;
  artifacts?: ResultArtifact[];
  inferenceTimeMs?: number;
}

/**
 * Convert a Worker result into display data. Artifact URLs come from the v1
 * response and are validated again by the evidence component before loading.
 */
export function toResultPresentation(result: ModuleResult, apiBaseUrl: string): ResultPresentation;
export function toResultPresentation(
  result: ModuleResult,
  apiBaseUrl: string,
): ResultPresentation {
  const data = result.data;
  const classStatistics = classStatisticsFrom(data);
  const mask = result.module_name === 'change_detection'
    ? result.artifacts.find((artifact) => artifact.kind === 'change_mask')
    : undefined;
  const resultImage = resultArtifactFor(result.module_name, result.artifacts);

  const maskUrl = artifactDownloadUrl(mask, apiBaseUrl);
  return compactPresentation({
    module: result.module_name,
    status: result.status,
    summary: result.summary,
    text: resultText(result.module_name, data, result.summary),
    maskUrl,
    resultImageUrl: artifactDownloadUrl(resultImage, apiBaseUrl),
    metrics: metricsFrom(data, classStatistics),
    annotations: result.module_name === 'change_detection' ? annotationsFrom(data) : undefined,
    topK: topKFrom(data),
    classStatistics,
    refusal: booleanValue(data.refusal),
    artifacts: result.artifacts,
    inferenceTimeMs: numberValue(data.inference_time_ms),
  });
}

function resultArtifactFor(moduleName: ModuleName, artifacts: ResultArtifact[]): ResultArtifact | undefined {
  const kind = moduleName === 'visual_grounding'
    ? 'grounding_overlay'
    : moduleName === 'object_counting'
      ? 'counting_overlay'
      : moduleName === 'semantic_segmentation'
        ? 'segmentation_overlay'
        : undefined;
  return kind ? artifacts.find((artifact) => artifact.kind === kind) : undefined;
}

function artifactDownloadUrl(artifact: ResultArtifact | undefined, apiBaseUrl: string): string | undefined {
  return controlledApiImageUrl(artifact?.download_url, apiBaseUrl, 'artifact-content');
}

function compactPresentation(presentation: ResultPresentation): ResultPresentation {
  return {
    ...presentation,
    ...(presentation.metrics?.length ? {} : { metrics: undefined }),
    ...(presentation.annotations?.length ? {} : { annotations: undefined }),
    ...(presentation.topK?.length ? {} : { topK: undefined }),
    ...(presentation.classStatistics?.length ? {} : { classStatistics: undefined }),
    ...(presentation.artifacts?.length ? {} : { artifacts: undefined }),
  };
}

function resultText(moduleName: ModuleName, data: Record<string, unknown>, summary: string): string {
  if (moduleName === 'image_captioning' || moduleName === 'change_captioning') {
    return stringValue(data.caption) ?? summary;
  }
  if (moduleName === 'visual_qa') return stringValue(data.answer) ?? summary;
  if (moduleName === 'scene_classification') return stringValue(data.label) ?? summary;
  return summary;
}

function metricsFrom(data: Record<string, unknown>, classStatistics: ClassStatistic[]): ResultMetric[] {
  const metrics: ResultMetric[] = [];
  appendMetric(metrics, '置信度', data.confidence);
  appendMetric(metrics, '定位置信度', data.iou_confidence);
  appendMetric(metrics, '目标数量', data.count);
  appendMetric(metrics, 'MIoU', data.estimated_miou);

  for (const changedObject of changedObjects(data)) {
    if (changedObject.count !== undefined) metrics.push({ label: `${changedObject.label} 变化目标`, value: changedObject.count });
    if (changedObject.areaPixels !== undefined) metrics.push({ label: `${changedObject.label} 变化像素`, value: changedObject.areaPixels });
  }

  for (const statistic of classStatistics) {
    if (statistic.pixels !== undefined) metrics.push({ label: `${statistic.label} 像素`, value: statistic.pixels });
    if (statistic.ratio !== undefined) metrics.push({ label: `${statistic.label} 占比`, value: statistic.ratio });
  }
  return metrics;
}

function appendMetric(metrics: ResultMetric[], label: string, rawValue: unknown): void {
  const value = numberValue(rawValue);
  if (value !== undefined) metrics.push({ label, value });
}

function topKFrom(data: Record<string, unknown>): TopKItem[] {
  if (!Array.isArray(data.top_k)) return [];
  return data.top_k.flatMap((item) => {
    if (!isRecord(item) || typeof item.label !== 'string') return [];
    const confidence = numberValue(item.confidence);
    return [{ label: item.label, ...(confidence === undefined ? {} : { confidence }) }];
  });
}

function classStatisticsFrom(data: Record<string, unknown>): ClassStatistic[] {
  const rawStatistics = Array.isArray(data.class_statistics)
    ? data.class_statistics
    : Array.isArray(data.classes)
      ? data.classes
      : [];
  return rawStatistics.flatMap((item) => {
    if (!isRecord(item)) return [];
    const label = stringValue(item.label) ?? stringValue(item.class_name) ?? stringValue(item.name);
    if (!label) return [];
    const pixels = numberValue(item.pixels) ?? numberValue(item.pixel_count);
    const ratio = numberValue(item.ratio) ?? numberValue(item.proportion);
    return [{ label, ...(pixels === undefined ? {} : { pixels }), ...(ratio === undefined ? {} : { ratio }) }];
  });
}

/** Use only explicit backend geometry; never manufacture annotations from labels or counts. */
function annotationsFrom(data: Record<string, unknown>): ResultAnnotation[] {
  const annotations = Array.isArray(data.annotations)
    ? data.annotations.flatMap(annotationFrom)
    : [];
  const changed = changedObjectAnnotations(data);
  if (annotations.length || changed.length) return [...annotations, ...changed];

  const box = xyxyBoxValue(data.bbox) ?? xywhBoxValue(data.box);
  if (box) return [{ label: '', box }];
  const point = pointValue(data.point);
  if (point) return [{ label: '', point }];
  return detectionAnnotations(data.detection_details);
}

interface ChangedObject {
  label: string;
  count?: number;
  areaPixels?: number;
  boxes: unknown[];
}

function changedObjects(data: Record<string, unknown>): ChangedObject[] {
  if (!Array.isArray(data.changed_objects)) return [];
  return data.changed_objects.flatMap((item) => {
    if (!isRecord(item)) return [];
    const label = stringValue(item.class_name);
    if (!label) return [];
    return [{
      label,
      ...(numberValue(item.count) === undefined ? {} : { count: numberValue(item.count) }),
      ...(numberValue(item.total_area_pixels) === undefined ? {} : { areaPixels: numberValue(item.total_area_pixels) }),
      boxes: Array.isArray(item.bbox_list) ? item.bbox_list : [],
    }];
  });
}

function changedObjectAnnotations(data: Record<string, unknown>): ResultAnnotation[] {
  const maskShape = maskShapeFrom(data.change_mask_data);
  return changedObjects(data).flatMap((item) => item.boxes.flatMap((rawBox) => {
    const box = changedObjectBox(rawBox, maskShape);
    return box ? [{ label: item.label, box }] : [];
  }));
}

function maskShapeFrom(value: unknown): [number, number] | undefined {
  if (!isRecord(value) || !Array.isArray(value.mask_array_shape) || value.mask_array_shape.length !== 2) return undefined;
  const [height, width] = value.mask_array_shape;
  return typeof height === 'number' && Number.isFinite(height) && height > 0
    && typeof width === 'number' && Number.isFinite(width) && width > 0
    ? [height, width]
    : undefined;
}

function changedObjectBox(value: unknown, shape: [number, number] | undefined): [number, number, number, number] | undefined {
  if (!isFiniteQuad(value) || !shape) return undefined;
  const [height, width] = shape;
  return xyxyBoxValue([
    value[0] / width,
    value[1] / height,
    value[2] / width,
    value[3] / height,
  ]);
}

function annotationFrom(raw: unknown): ResultAnnotation[] {
  if (!isRecord(raw)) return [];
  const box = xywhBoxValue(raw.box) ?? xyxyBoxValue(raw.bbox);
  const point = pointValue(raw.point);
  if (!box && !point) return [];
  const label = stringValue(raw.label) ?? '';
  const imageIndex = numberValue(raw.image_index);
  return [{
    label,
    ...(imageIndex === undefined ? {} : { imageIndex }),
    ...(box === undefined ? {} : { box }),
    ...(point === undefined ? {} : { point }),
  }];
}

function detectionAnnotations(value: unknown): ResultAnnotation[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (!isRecord(item)) return [];
    const box = xyxyBoxValue(item.bbox);
    return box ? [{ label: '', box }] : [];
  });
}

function xywhBoxValue(value: unknown): [number, number, number, number] | undefined {
  if (!isFiniteQuad(value)) return undefined;
  const [x, y, width, height] = value;
  return width > 0 && height > 0 ? [x, y, width, height] : undefined;
}

function xyxyBoxValue(value: unknown): [number, number, number, number] | undefined {
  if (!isFiniteQuad(value)) return undefined;
  const [x1, y1, x2, y2] = value;
  const width = x2 - x1;
  const height = y2 - y1;
  return width > 0 && height > 0 ? [x1, y1, width, height] : undefined;
}

function isFiniteQuad(value: unknown): value is [number, number, number, number] {
  return Array.isArray(value)
    && value.length === 4
    && value.every((item) => typeof item === 'number' && Number.isFinite(item));
}

function pointValue(value: unknown): [number, number] | undefined {
  return Array.isArray(value) && value.length === 2 && value.every((item) => typeof item === 'number' && Number.isFinite(item))
    ? value as [number, number]
    : undefined;
}

function stringValue(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value : undefined;
}

function numberValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function booleanValue(value: unknown): boolean | undefined {
  return typeof value === 'boolean' ? value : undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
