import { describe, expect, it } from 'vitest';
import { additionalModules, defaultHomeTask, homeTasks, quickModuleEntries, resolveHomeTaskModelHint } from './home-task';

describe('home task configuration', () => {
  it('maps each home task to its module and evidence requirement', () => {
    expect(defaultHomeTask).toBe(homeTasks.change);
    expect(homeTasks.change).toMatchObject({
      key: 'change',
      module: 'change_captioning',
      evidenceMode: 'temporal',
    });
    expect(homeTasks.count).toMatchObject({
      key: 'count',
      module: 'object_counting',
      evidenceMode: 'single',
      title: '新建目标定位与计数任务',
      prompt: '统计图中飞机数量，并在右侧影像中标注位置。',
    });
    expect(homeTasks.vqa).toMatchObject({
      key: 'vqa',
      module: 'visual_qa',
      evidenceMode: 'single',
    });
  });

  it('keeps the three Chinese quick-task semantics and exposes the four additional modules', () => {
    expect(homeTasks.change.title).toBe('新建双时相变化分析任务');
    expect(homeTasks.count.title).toBe('新建目标定位与计数任务');
    expect(homeTasks.vqa.title).toBe('新建影像问答任务');
    expect(additionalModules).toEqual([
      'image_captioning',
      'visual_grounding',
      'scene_classification',
      'semantic_segmentation',
    ]);
  });

  it('defines the ordered labels and details for all eight module shortcuts', () => {
    expect(quickModuleEntries).toEqual([
      { module: 'change_detection', label: '变化检测', detail: '检测双时相变化' },
      { module: 'change_captioning', label: '变化描述', detail: '描述双时相变化' },
      { module: 'image_captioning', label: '影像描述', detail: '生成单张影像描述' },
      { module: 'visual_qa', label: '视觉问答', detail: '基于影像回答' },
      { module: 'visual_grounding', label: '视觉定位', detail: '定位指定地物' },
      { module: 'object_counting', label: '目标计数', detail: '框选并统计目标' },
      { module: 'scene_classification', label: '场景分类', detail: '识别影像场景' },
      { module: 'semantic_segmentation', label: '语义分割', detail: '分割影像地物' },
    ]);
  });

  it('uses change captioning for ordinary change descriptions', () => {
    expect(resolveHomeTaskModelHint(homeTasks.change, '比较两期影像并描述新增建筑')).toBe('change_captioning');
  });

  it.each([
    '请进行变化检测并输出变化掩膜',
    '检测变化区域',
    'run change detection for these images',
    'generate a change mask',
  ])('routes explicit change-detection intent to change_detection: %s', (instruction) => {
    expect(resolveHomeTaskModelHint(homeTasks.change, instruction)).toBe('change_detection');
  });

  it('keeps non-change task model guards unchanged', () => {
    expect(resolveHomeTaskModelHint(homeTasks.count, '统计飞机数量')).toBeUndefined();
    expect(resolveHomeTaskModelHint(homeTasks.vqa, '这是什么地物？')).toBeUndefined();
  });
});
