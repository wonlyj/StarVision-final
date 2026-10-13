import type { EvidenceMode, ModuleName } from './module-contract';

export type { EvidenceMode } from './module-contract';

export type HomeTaskKey = 'change' | 'count' | 'vqa';
export interface HomeTask {
  key: HomeTaskKey;
  module: ModuleName;
  evidenceMode: EvidenceMode;
  title: string;
  prompt: string;
}

export const homeTasks = {
  change: {
    key: 'change',
    module: 'change_captioning',
    evidenceMode: 'temporal',
    title: '新建双时相变化分析任务',
    prompt: '对比两期港区影像，标出新增建筑，并生成变化描述。',
  },
  count: {
    key: 'count',
    module: 'object_counting',
    evidenceMode: 'single',
    title: '新建目标定位与计数任务',
    prompt: '统计图中飞机数量，并在右侧影像中标注位置。',
  },
  vqa: {
    key: 'vqa',
    module: 'visual_qa',
    evidenceMode: 'single',
    title: '新建影像问答任务',
    prompt: '这张卫星图中主要是什么地物？判断依据是什么？',
  },
} satisfies Record<HomeTaskKey, HomeTask>;

export const defaultHomeTask = homeTasks.change;

export interface QuickModuleEntry {
  module: ModuleName;
  label: string;
  detail: string;
}

export const quickModuleEntries: QuickModuleEntry[] = [
  { module: 'change_detection', label: '变化检测', detail: '检测双时相变化' },
  { module: 'change_captioning', label: '变化描述', detail: '描述双时相变化' },
  { module: 'image_captioning', label: '影像描述', detail: '生成单张影像描述' },
  { module: 'visual_qa', label: '视觉问答', detail: '基于影像回答' },
  { module: 'visual_grounding', label: '视觉定位', detail: '定位指定地物' },
  { module: 'object_counting', label: '目标计数', detail: '框选并统计目标' },
  { module: 'scene_classification', label: '场景分类', detail: '识别影像场景' },
  { module: 'semantic_segmentation', label: '语义分割', detail: '分割影像地物' },
];

export const additionalModules: ModuleName[] = [
  'image_captioning',
  'visual_grounding',
  'scene_classification',
  'semantic_segmentation',
];

const explicitChangeDetectionIntent = /变化检测|检测变化|掩膜|变化区域|\bchange\s+detection\b|\bmask\b/i;

/** Resolve the direct local-model hint without bypassing unsupported task guards. */
export function resolveHomeTaskModelHint(
  task: HomeTask,
  instruction: string,
): Extract<ModuleName, 'image_captioning' | 'change_captioning' | 'change_detection'> | undefined {
  if (task.key !== 'change' || task.evidenceMode !== 'temporal') return undefined;
  return explicitChangeDetectionIntent.test(instruction) ? 'change_detection' : 'change_captioning';
}
