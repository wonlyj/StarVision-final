import { describe, expect, it } from 'vitest';
import { assetRolesFor, moduleFormFor, parametersFor } from './module-contract';

describe('eight-module form contract', () => {
  it('maps temporal assets in chronological order', () => {
    expect(assetRolesFor('change_detection', ['ast_t1', 'ast_t2'])).toEqual([
      { asset_id: 'ast_t1', role: 'image_t1' },
      { asset_id: 'ast_t2', role: 'image_t2' },
    ]);
  });

  it.each(['change_detection', 'change_captioning'] as const)(
    'rejects an incomplete temporal input for %s',
    (moduleName) => {
      expect(() => assetRolesFor(moduleName, ['ast_t1'])).toThrow('需要前时相与后时相两张影像');
    },
  );

  it.each([
    'image_captioning',
    'visual_qa',
    'visual_grounding',
    'object_counting',
    'scene_classification',
    'semantic_segmentation',
  ] as const)('maps a single image role for %s', (moduleName) => {
    expect(assetRolesFor(moduleName, ['ast_1'])).toEqual([{ asset_id: 'ast_1', role: 'image' }]);
    expect(() => assetRolesFor(moduleName, ['ast_1', 'ast_2'])).toThrow('该模块需要一张输入影像');
  });

  it('provides every specified module default', () => {
    expect(moduleFormFor('change_detection')).toMatchObject({
      evidenceMode: 'temporal',
      defaults: { confidence_threshold: 0.5 },
    });
    expect(moduleFormFor('change_captioning').defaults).toEqual({ language: 'zh', detailed: true });
    expect(moduleFormFor('image_captioning').defaults).toEqual({ language: 'zh', style: 'detailed' });
    expect(moduleFormFor('scene_classification').defaults).toEqual({ top_k: 1 });
    expect(moduleFormFor('semantic_segmentation').defaults).toEqual({});
  });

  it('exposes backend field types, enums and numeric ranges', () => {
    expect(moduleFormFor('change_detection').fields).toEqual([
      { name: 'confidence_threshold', label: '置信度阈值', type: 'number', required: false, minimum: 0, maximum: 1, defaultValue: 0.5 },
    ]);
    expect(moduleFormFor('change_captioning').fields).toEqual(expect.arrayContaining([
      { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
      { name: 'detailed', label: '详细描述', type: 'boolean', required: false, defaultValue: true },
    ]));
    expect(moduleFormFor('image_captioning').fields).toEqual(expect.arrayContaining([
      { name: 'style', label: '描述风格', type: 'string', required: false, enum: ['detailed', 'concise', 'bullet_points'], defaultValue: 'detailed' },
    ]));
    expect(moduleFormFor('visual_qa').fields).toEqual([
      { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
    ]);
    expect(moduleFormFor('object_counting').fields).toEqual([
      { name: 'object_type', label: '目标类型', type: 'string', required: true },
      { name: 'region', label: '指定区域', type: 'string', required: false },
    ]);
    expect(moduleFormFor('scene_classification').fields).toEqual([
      { name: 'top_k', label: '候选类别数量', type: 'integer', required: false, minimum: 1, maximum: 10, defaultValue: 1 },
    ]);
  });

  it('makes object type a visible required counting field', () => {
    expect(moduleFormFor('object_counting').fields[0]).toMatchObject({ name: 'object_type', required: true });
    expect(moduleFormFor('object_counting').defaults).toEqual({});
  });

  it('uses trimmed instructions only for explicit question and referring-expression fields', () => {
    expect(parametersFor('visual_qa', '  港区中有几艘船？  ', {})).toEqual({
      language: 'zh',
      question: '港区中有几艘船？',
    });
    expect(parametersFor('visual_grounding', '  红色屋顶建筑  ', {})).toEqual({
      referring_expression: '红色屋顶建筑',
    });
  });

  it('never guesses object type from the instruction', () => {
    expect(() => parametersFor('object_counting', '请统计图中的飞机数量', {})).toThrow('请填写目标类型');
    expect(parametersFor('object_counting', '请统计图中的飞机数量', { object_type: '  飞机 ' })).toEqual({
      object_type: '飞机',
    });
  });

  it('throws a visible error before fetch when the counting target is blank', () => {
    expect(() => parametersFor('object_counting', '统计图中的飞机', { object_type: '  ' })).toThrow('请填写目标类型');
  });

  it.each([
    ['visual_qa', '   ', '请填写影像问题'],
    ['visual_grounding', '\n\t', '请填写定位描述'],
  ] as const)('rejects blank natural-language content for %s before fetch', (moduleName, content, message) => {
    expect(() => parametersFor(moduleName, content, {})).toThrow(message);
  });

  it('merges parsed form values with defaults using backend parameter types', () => {
    expect(parametersFor('change_detection', '', {
      confidence_threshold: '0.75',
    })).toEqual({ confidence_threshold: 0.75 });
    expect(parametersFor('object_counting', '', {
      object_type: ' 飞机 ',
      region: ' 码头区域 ',
    })).toEqual({ object_type: '飞机', region: '码头区域' });
  });

  it('does not serialize retired Web API parameters even if stale UI values remain', () => {
    expect(parametersFor('change_detection', '', {
      return_mask_image: false,
      confidence_threshold: 0.7,
    })).toEqual({ confidence_threshold: 0.7 });
    expect(parametersFor('visual_qa', '有几艘船？', {
      question_type: 'quantity',
    })).toEqual({ language: 'zh', question: '有几艘船？' });
    expect(parametersFor('object_counting', '', {
      object_type: '船只',
      counting_mode: 'regional',
    })).toEqual({ object_type: '船只' });
  });

  it.each([
    ['change_detection', { confidence_threshold: '1.1' }, '参数 confidence_threshold 不能大于 1'],
    ['change_detection', { confidence_threshold: true }, '参数 confidence_threshold 必须为数字'],
    ['change_detection', { confidence_threshold: null }, '参数 confidence_threshold 必须为数字'],
    ['scene_classification', { top_k: null }, '参数 top_k 必须为数字'],
    ['scene_classification', { top_k: '3.5' }, '参数 top_k 必须为整数'],
  ] as const)('rejects an invalid typed value for %s', (moduleName, values, message) => {
    expect(() => parametersFor(moduleName, '问题', values)).toThrow(message);
  });
});
