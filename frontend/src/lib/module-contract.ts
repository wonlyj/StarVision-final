/** The stable front-end contract for every module exposed by the v1 API. */
import type { AssetReference } from './api';

export type ModuleName =
  | 'change_detection'
  | 'change_captioning'
  | 'image_captioning'
  | 'visual_qa'
  | 'visual_grounding'
  | 'object_counting'
  | 'scene_classification'
  | 'semantic_segmentation';

export type EvidenceMode = 'single' | 'temporal';

export interface ModuleFormField {
  name: string;
  label: string;
  type: 'string' | 'boolean' | 'number' | 'integer';
  required: boolean;
  defaultValue?: string | number | boolean;
  enum?: string[];
  minimum?: number;
  maximum?: number;
}

export interface ModuleForm {
  evidenceMode: EvidenceMode;
  fields: ModuleFormField[];
  defaults: Record<string, string | number | boolean>;
}

const moduleForms: Record<ModuleName, ModuleForm> = {
  change_detection: {
    evidenceMode: 'temporal',
    fields: [
      { name: 'confidence_threshold', label: '置信度阈值', type: 'number', required: false, minimum: 0, maximum: 1, defaultValue: 0.5 },
    ],
    defaults: { confidence_threshold: 0.5 },
  },
  change_captioning: {
    evidenceMode: 'temporal',
    fields: [
      { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
      { name: 'detailed', label: '详细描述', type: 'boolean', required: false, defaultValue: true },
    ],
    defaults: { language: 'zh', detailed: true },
  },
  image_captioning: {
    evidenceMode: 'single',
    fields: [
      { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
      { name: 'style', label: '描述风格', type: 'string', required: false, enum: ['detailed', 'concise', 'bullet_points'], defaultValue: 'detailed' },
    ],
    defaults: { language: 'zh', style: 'detailed' },
  },
  visual_qa: {
    evidenceMode: 'single',
    fields: [
      { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
    ],
    defaults: { language: 'zh' },
  },
  visual_grounding: {
    evidenceMode: 'single',
    fields: [],
    defaults: {},
  },
  object_counting: {
    evidenceMode: 'single',
    fields: [
      { name: 'object_type', label: '目标类型', type: 'string', required: true },
      { name: 'region', label: '指定区域', type: 'string', required: false },
    ],
    defaults: {},
  },
  scene_classification: {
    evidenceMode: 'single',
    fields: [
      { name: 'top_k', label: '候选类别数量', type: 'integer', required: false, minimum: 1, maximum: 10, defaultValue: 1 },
    ],
    defaults: { top_k: 1 },
  },
  semantic_segmentation: {
    evidenceMode: 'single',
    fields: [],
    defaults: {},
  },
};

export function moduleFormFor(moduleName: ModuleName): ModuleForm {
  return moduleForms[moduleName];
}

export function assetRolesFor(moduleName: ModuleName, assetIds: string[]): AssetReference[] {
  if (moduleFormFor(moduleName).evidenceMode === 'temporal') {
    if (assetIds.length !== 2) throw new Error('需要前时相与后时相两张影像');
    return [
      { asset_id: assetIds[0], role: 'image_t1' },
      { asset_id: assetIds[1], role: 'image_t2' },
    ];
  }

  if (assetIds.length !== 1) throw new Error('该模块需要一张输入影像');
  return [{ asset_id: assetIds[0], role: 'image' }];
}

export function parametersFor(
  moduleName: ModuleName,
  content: string,
  values: Record<string, unknown>,
): Record<string, unknown> {
  const form = moduleFormFor(moduleName);
  const parameters: Record<string, unknown> = { ...form.defaults };
  const trimmedContent = content.trim();

  for (const field of form.fields) {
    const value = parseFieldValue(field, values[field.name]);
    if (value !== undefined) parameters[field.name] = value;
  }

  if (moduleName === 'visual_qa') {
    if (!trimmedContent) throw new Error('请填写影像问题');
    return { ...parameters, question: trimmedContent };
  }
  if (moduleName === 'visual_grounding') {
    if (!trimmedContent) throw new Error('请填写定位描述');
    return { ...parameters, referring_expression: trimmedContent };
  }

  return parameters;
}

function parseFieldValue(field: ModuleFormField, rawValue: unknown): string | number | boolean | undefined {
  if (rawValue === undefined || (typeof rawValue === 'string' && rawValue.trim() === '')) {
    if (field.required && field.name === 'object_type') throw new Error('请填写目标类型');
    if (field.required) throw new Error(`请填写${field.label}`);
    return undefined;
  }

  let value: string | number | boolean;
  if (field.type === 'string') {
    if (typeof rawValue !== 'string') throw new Error(`参数 ${field.name} 必须为文本`);
    value = rawValue.trim();
  } else if (field.type === 'boolean') {
    if (typeof rawValue === 'boolean') value = rawValue;
    else if (typeof rawValue === 'string' && rawValue.trim().toLowerCase() === 'true') value = true;
    else if (typeof rawValue === 'string' && rawValue.trim().toLowerCase() === 'false') value = false;
    else throw new Error(`参数 ${field.name} 必须为布尔值`);
  } else {
    if (typeof rawValue !== 'number' && typeof rawValue !== 'string') {
      throw new Error(`参数 ${field.name} 必须为数字`);
    }
    const numberValue = typeof rawValue === 'number' ? rawValue : Number(rawValue);
    if (!Number.isFinite(numberValue)) throw new Error(`参数 ${field.name} 必须为数字`);
    if (field.type === 'integer' && !Number.isInteger(numberValue)) throw new Error(`参数 ${field.name} 必须为整数`);
    if (field.minimum !== undefined && numberValue < field.minimum) throw new Error(`参数 ${field.name} 不能小于 ${field.minimum}`);
    if (field.maximum !== undefined && numberValue > field.maximum) throw new Error(`参数 ${field.name} 不能大于 ${field.maximum}`);
    value = numberValue;
  }

  if (field.enum && (typeof value !== 'string' || !field.enum.includes(value))) {
    throw new Error(`参数 ${field.name} 取值无效`);
  }
  return value;
}
