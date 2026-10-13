import type { ModuleName } from '../lib/module-contract';
import type { ResultPresentation } from '../lib/result-presentation';
import { useProtectedImageSource } from '../lib/use-protected-image-source';

interface ResultWorkbenchProps {
  presentation: ResultPresentation;
  instruction: string;
  requestLabel?: string;
  resultOrigin?: 'mock' | 'unknown';
  developmentSessionId?: string;
  apiBaseUrl?: string;
}

const moduleMeta: Record<ModuleName, { eyebrow: string; title: string }> = {
  change_detection: { eyebrow: '变化检测', title: '变化检测结果' },
  change_captioning: { eyebrow: '变化描述', title: '时相变化分析结果' },
  image_captioning: { eyebrow: '影像描述', title: '影像智能分析结果' },
  visual_qa: { eyebrow: '视觉问答', title: '影像智能分析结果' },
  visual_grounding: { eyebrow: '视觉定位', title: '目标定位结果' },
  object_counting: { eyebrow: '目标计数', title: '目标计数结果' },
  scene_classification: { eyebrow: '场景分类', title: '场景分类结果' },
  semantic_segmentation: { eyebrow: '语义分割', title: '语义分割结果' },
};

export function ResultWorkbench({ presentation, instruction, requestLabel, resultOrigin = 'unknown', developmentSessionId, apiBaseUrl }: ResultWorkbenchProps) {
  const meta = moduleMeta[presentation.module];
  const heading = requestLabel?.trim() || meta.title;
  const maskLabel = presentation.module === 'semantic_segmentation' ? '语义分割掩膜' : '变化掩膜';
  const hasVisualEvidence = Boolean(presentation.maskUrl || presentation.annotations?.length);
  const originLabel = resultOrigin === 'mock' ? '模拟模型结果' : '模型结果';

  return <section className="result-workbench" aria-live="polite" aria-label={`模块结果：${presentation.module}`}>
    <header className="result-workbench-header">
      <div><small>{originLabel} · {meta.eyebrow}</small><h2>{heading}</h2></div>
      <span>{!presentation.status || presentation.status === 'success' ? '● 推理完成' : `● ${presentation.status}`}</span>
    </header>
    <p className="result-instruction">任务：{instruction}</p>
    <div className="result-workbench-divider" />
    {presentation.refusal ? <div className="result-refusal" role="status">
      <small>模型拒答</small>
      <p>{presentation.text || presentation.summary || '当前影像不足以支持可靠回答。'}</p>
    </div> : null}
    {!presentation.refusal ? <div className="result-summary-card">
      <small>主要发现</small>
      <p>{presentation.text || presentation.summary || '模型暂未返回文字结论。'}</p>
    </div> : null}
    {presentation.metrics?.length ? <dl className="result-metrics">
      {presentation.metrics.map((metric) => <div key={`${metric.label}-${metric.value}`}><dt>{metric.label}</dt><dd>{metric.value}</dd></div>)}
    </dl> : null}
    {presentation.topK?.length ? <section className="result-top-k" aria-label="候选场景">
      <small>候选场景</small>
      <ul>{presentation.topK.map((item) => <li key={item.label}><span>{item.label}</span>{item.confidence !== undefined ? <strong>{(item.confidence * 100).toFixed(1)}%</strong> : null}</li>)}</ul>
    </section> : null}
    {presentation.classStatistics?.length ? <section className="result-class-statistics" aria-label="类别统计">
      <small>类别统计</small>
      <ul>{presentation.classStatistics.map((item) => <li key={item.label}><span>{item.label}</span>{item.pixels !== undefined ? <span>{item.pixels} px</span> : null}{item.ratio !== undefined ? <span>{(item.ratio * 100).toFixed(1)}%</span> : null}</li>)}</ul>
    </section> : null}
    {presentation.maskUrl ? <ProtectedResultImage src={presentation.maskUrl} alt={maskLabel} developmentSessionId={developmentSessionId} apiBaseUrl={apiBaseUrl} /> : null}
    {hasVisualEvidence ? <div className="result-visual-status">
      <span>{presentation.maskUrl ? maskLabel : '空间标注'}</span>
      <p>{presentation.maskUrl ? '已生成受保护的结果图层，可与原始遥感影像对照。' : `已收到 ${presentation.annotations?.length ?? 0} 个空间标注。`}</p>
    </div> : null}
    <footer className="result-workbench-footer">
      <span>模型模块：{meta.eyebrow}</span>
      {presentation.inferenceTimeMs !== undefined ? <span>推理耗时：{Math.round(presentation.inferenceTimeMs)} ms</span> : null}
    </footer>
  </section>;
}

function ProtectedResultImage({ src, alt, developmentSessionId, apiBaseUrl }: { src: string; alt: string; developmentSessionId?: string; apiBaseUrl?: string }) {
  const image = useProtectedImageSource(src, developmentSessionId, apiBaseUrl);
  if (image.loading) return <div className="result-mask-preview" role="status">正在加载结果影像…</div>;
  if (!image.src || image.failed) return <div className="result-mask-preview" role="status">结果影像加载失败</div>;
  return <figure className="result-mask-preview"><img src={image.src} alt={alt} /><figcaption>{alt}</figcaption></figure>;
}
