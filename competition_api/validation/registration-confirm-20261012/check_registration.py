"""Compare deployment files with the pinned registration baseline; no GPU load."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import uuid


BASELINES = {
    'participating-weights.SHA256SUMS.txt': (
        '930d9d3b841d170982c50e3e01a4eba5a13379ed4e55bc7714a0970ad59159c1', 5,
    ),
    'inference-source-config.SHA256SUMS.txt': (
        'a198a16b016ec3b58566fc52f78b83e8a5d3d4c14ffb2863e0d5dd263d719863', 55,
    ),
}
EXPECTED_COUNTS = {
    'base_qwen2_vl_2b': 2208985600,
    'visual_qa_lora': 73859072,
    'change_captioning_lora': 8716288,
    'visual_grounding_head': 10387852,
}
EXPECTED_PYTHON = Path('/media/lxb/miniconda3/envs/starvision-eval/bin/python')


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(project: Path, directory: Path, filename: str) -> dict:
    expected_digest, expected_count = BASELINES[filename]
    manifest_path = directory / filename
    data = manifest_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError('baseline manifest hash mismatch: ' + filename)
    rows = data.decode('utf-8').splitlines()
    if len(rows) != expected_count:
        raise ValueError('baseline manifest row count mismatch: ' + filename)
    result = {'manifest': filename, 'baseline_sha256': expected_digest, 'files': []}
    for row in rows:
        expected, relative = row.split('  ', 1)
        path = project / relative
        try:
            if not path.resolve().is_relative_to(project):
                raise ValueError('path resolves outside project')
            actual = digest_file(path)
            matched = actual == expected
            record = {'path': relative, 'expected': expected, 'actual': actual, 'match': matched}
        except (OSError, ValueError) as exc:
            matched = False
            record = {'path': relative, 'match': False, 'error': type(exc).__name__}
        result['files'].append(record)
        if not matched:
            print('FILE_DIFFERENT_OR_MISSING: ' + relative)
            if 'actual' in record:
                print('  expected=' + expected + ' actual=' + record['actual'])
    result['matched_count'] = sum(row['match'] for row in result['files'])
    result['expected_count'] = expected_count
    result['passed'] = result['matched_count'] == expected_count
    label = 'WEIGHTS_HASH' if expected_count == 5 else 'SOURCE_CONFIG_HASH'
    print(label + ('_OK' if result['passed'] else '_FAILED') +
          ': ' + str(result['matched_count']) + '/' + str(expected_count))
    return result


def safetensors_count(path: Path) -> int:
    with path.open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        if not 0 < length < 16 * 1024 * 1024:
            raise ValueError('invalid safetensors header length')
        header = json.loads(handle.read(length))
    return sum(math.prod(value['shape']) for name, value in header.items() if name != '__metadata__')


def parameter_counts(project: Path) -> dict:
    # Read only the safetensors JSON headers, then instantiate the small head on CPU.
    model_dir = project / 'models/Qwen2-VL-2B-Instruct'
    counts = {
        'base_qwen2_vl_2b': sum(safetensors_count(model_dir / filename) for filename in (
            'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
        )),
        'visual_qa_lora': safetensors_count(project / 'modules/visual_qa/weights/lora_adapter/adapter_model.safetensors'),
        'change_captioning_lora': safetensors_count(project / 'modules/change_captioning/weights/lora_adapter/adapter_model.safetensors'),
    }
    module = importlib.import_module('modules.visual_grounding.src.model')
    head, metadata = module.load_grounding_checkpoint(
        str(project / 'modules/visual_grounding/weights/grounding_head.pth'),
        default_config=module.grounding_model_config({}),
    )
    assert all(parameter.device.type == 'cpu' for parameter in head.parameters())
    counts['visual_grounding_head'] = sum(parameter.numel() for parameter in head.parameters())
    for name, count in counts.items():
        print('PARAMETER_COUNT ' + name + '=' + str(count))
    total = sum(counts.values())
    print('TOTAL_UNIQUE_PARAMETERS=' + str(total))
    print('TOTAL_UNIQUE_PARAMETERS_B=' + format(total / 1_000_000_000, '.9f'))
    matched = counts == EXPECTED_COUNTS and total == 2301948812
    print('PARAMETER_COUNTS_OK' if matched else 'PARAMETER_COUNTS_FAILED')
    return {'counts': counts, 'total': total, 'total_B': total / 1e9, 'passed': matched,
            'grounding_model_config': metadata.get('model_config')}


def argument_value(argv: list[str], name: str, default: str) -> str:
    for index, argument in enumerate(argv):
        if argument == name:
            if index + 1 >= len(argv):
                raise ValueError('missing value for ' + name)
            return argv[index + 1]
        if argument.startswith(name + '='):
            return argument.partition('=')[2]
    return default


def active_service(project: Path, unit: str) -> dict:
    if sys.platform != 'linux':
        raise ValueError('service checks require Linux')
    details = subprocess.run(
        ['systemctl', 'show', unit, '--no-pager', '-p', 'ActiveState', '-p', 'SubState', '-p', 'MainPID',
         '-p', 'WorkingDirectory', '-p', 'ExecMainStartTimestamp'],
        check=True, text=True, capture_output=True,
    ).stdout
    properties = dict(line.split('=', 1) for line in details.splitlines() if '=' in line)
    if properties.get('ActiveState') != 'active' or properties.get('SubState') != 'running':
        raise ValueError('model API service is not active/running')
    pid = int(properties['MainPID'])
    if pid <= 0:
        raise ValueError('invalid service PID')
    process = Path('/proc') / str(pid)
    cwd = (process / 'cwd').resolve(strict=True)
    if cwd != project or Path(properties['WorkingDirectory']).resolve() != project:
        raise ValueError('active service uses a different project directory')
    argv = [item.decode('utf-8') for item in (process / 'cmdline').read_bytes().split(b'\0') if item]
    if not argv or Path(argv[0]).resolve() != EXPECTED_PYTHON.resolve():
        raise ValueError('active service uses a different Python environment')
    if '-m' not in argv or argv[argv.index('-m') + 1:argv.index('-m') + 3] != ['competition_api', 'serve']:
        raise ValueError('active service is not competition_api serve')
    config_path = Path(argument_value(argv, '--config', str(project / 'configs/competition-api.yaml')))
    if not config_path.is_absolute():
        config_path = cwd / config_path
    if config_path.resolve() != (project / 'configs/competition-api.yaml').resolve():
        raise ValueError('active service uses a different competition config')
    # Do not print raw command lines or environments: they may contain credentials.
    overrides = {}
    for item in (process / 'environ').read_bytes().split(b'\0'):
        name, separator, value = item.partition(b'=')
        if separator and name.startswith(b'STARVISION__'):
            overrides[name.decode('utf-8')] = value.decode('utf-8')
    loader = importlib.import_module('configs.loader')
    expected_config = loader.load_config(str(config_path), environ={})
    actual_config = loader.load_config(str(config_path), environ=overrides)
    if expected_config != actual_config:
        print('CONFIG_OVERRIDE_NAMES: ' + ', '.join(sorted(overrides)))
        raise ValueError('service environment changes the registered configuration')
    module_configs = loader.build_module_configs(actual_config)
    expected_paths = {
        'visual_qa': ('adapter_path', project / 'modules/visual_qa/weights/lora_adapter'),
        'change_captioning': ('adapter_path', project / 'modules/change_captioning/weights/lora_adapter'),
        'visual_grounding': ('checkpoint', project / 'modules/visual_grounding/weights/grounding_head.pth'),
    }
    if Path(actual_config['orchestrator']['mllm_model']).resolve() != (project / 'models/Qwen2-VL-2B-Instruct').resolve():
        raise ValueError('effective config points to a different Qwen base')
    for name, (key, expected_path) in expected_paths.items():
        config = module_configs[name]
        if Path(config[key]).resolve() != expected_path.resolve() or config.get('mock_mode') or not config.get('enabled', True):
            raise ValueError('effective config does not match real registered module: ' + name)
    print('SERVICE_CONFIG_OK')
    print('MODEL_API_PID=' + str(pid))
    print('MODEL_API_STARTED=' + properties.get('ExecMainStartTimestamp', ''))
    print('MODEL_API_PROJECT=' + str(cwd))
    print('MODEL_API_PYTHON=' + argv[0])
    return {'passed': True, 'unit': unit, 'pid': pid, 'project': str(cwd), 'python': argv[0],
            'config': str(config_path), 'started': properties.get('ExecMainStartTimestamp')}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--check-service', default=None)
    args = parser.parse_args()
    project = args.project.expanduser().resolve(strict=True)
    directory = Path(__file__).resolve().parent
    sys.path.insert(0, str(project))
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'project': str(project), 'passed': False}
    code = 1
    try:
        report['manifests'] = [verify_manifest(project, directory, filename) for filename in BASELINES]
        if not all(result['passed'] for result in report['manifests']):
            raise ValueError('deployment files do not match the local registration baseline')
        report['parameters'] = parameter_counts(project)
        if not report['parameters']['passed']:
            raise ValueError('parameter counts do not match the registration baseline')
        if args.check_service:
            report['service'] = active_service(project, args.check_service)
        report['passed'] = True
        code = 0
    except (Exception, KeyboardInterrupt) as exc:
        # Error messages are controlled by this script; avoid serializing environments.
        print('REGISTRATION_CHECK_FAILED: ' + type(exc).__name__)
        if isinstance(exc, ValueError):
            print(str(exc))
        report['error_type'] = type(exc).__name__
    finally:
        filename = 'audit-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8] + '.json'
        output = directory / filename
        with output.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        print('AUDIT_REPORT=' + str(output))
    print('REGISTRATION_CHECK_PASSED' if code == 0 else 'REGISTRATION_CHECK_NOT_PASSED')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
