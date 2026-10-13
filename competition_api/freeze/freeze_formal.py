"""Prepare a package-only systemd override and record the formal deployment.

Run on Linux as the deployment user. This tool never restarts services itself,
never prints secrets, and never changes inference code or model weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request


UNIT = 'starvision-eval.service'
TUNNEL = 'starvision-quick-tunnel.service'
DATASET = 'rsu-formal800-v3'
ENV_FILE = Path('/home/lxb/.config/starvision-eval/service.env')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def property_value(unit, name):
    return subprocess.run(['systemctl', 'show', unit, '-p', name, '--value'],
                          check=True, capture_output=True, text=True).stdout.strip()


def process_info():
    pid = int(property_value(UNIT, 'MainPID'))
    if pid <= 0 or property_value(UNIT, 'ActiveState') != 'active':
        raise ValueError('model service is not running')
    root = Path('/proc') / str(pid)
    argv = [p.decode('utf-8') for p in (root / 'cmdline').read_bytes().split(b'\0') if p]
    env = {}
    for item in (root / 'environ').read_bytes().split(b'\0'):
        name, separator, value = item.partition(b'=')
        if separator:
            env[name.decode('utf-8')] = value.decode('utf-8')
    key = env.get('MODEL_API_KEY', '')
    if len(key) < 32:
        raise ValueError('active model API key is invalid; do not print the key')
    return pid, argv, key


def package_argument(argv):
    matches = []
    for index, argument in enumerate(argv):
        if argument == '--package':
            if index + 1 >= len(argv):
                raise ValueError('missing package argument')
            matches.append((index, index + 1, argv[index + 1]))
        elif argument.startswith('--package='):
            matches.append((index, None, argument.partition('=')[2]))
    if len(matches) != 1:
        raise ValueError('expected exactly one package argument')
    return matches[0]


def replace_package(argv, package):
    updated = list(argv)
    index, value_index, _ = package_argument(updated)
    if value_index is None:
        updated[index] = '--package=' + str(package)
    else:
        updated[value_index] = str(package)
    return updated


def systemd_word(value):
    if any(char in value for char in ('\x00', '\n', '\r')):
        raise ValueError('invalid control character in service argument')
    # Percent specifiers and variable expansion must preserve literal arguments.
    value = value.replace('\\', '\\\\').replace('"', '\\"')
    value = value.replace('%', '%%').replace('$', '$$')
    return '"' + value + '"'


def locate_package(explicit):
    roots = ([Path(explicit)] if explicit else [
        Path('/media/lxb/StarVision-deploy/datasets/rsu-formal800-v3'),
        Path('/datasets/rsu-formal800-v3'),
    ])
    matches = set()
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for manifest in root.rglob('manifest.json'):
            if manifest.is_symlink() or not (manifest.parent / 'assets').is_dir():
                continue
            data = json.loads(manifest.read_text(encoding='utf-8'))
            if data.get('dataset_id') == DATASET:
                matches.add(manifest.parent.resolve())
    if len(matches) != 1:
        raise ValueError('expected one formal package; use --package with the directory containing manifest.json and assets')
    return matches.pop()


def load_checker(directory):
    spec = importlib.util.spec_from_file_location('registration_checker', directory / 'check_registration.py')
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker


def release_info(directory):
    data = json.loads((directory / 'release.json').read_text(encoding='utf-8'))
    if not re.fullmatch(r'[0-9a-f]{40}', data.get('git_commit', '')):
        raise ValueError('invalid release Git commit')
    if data.get('repository') != 'git@github.com:wonlyj/StarVision-final.git':
        raise ValueError('unexpected release repository')
    for name, digest in data['tool_sha256'].items():
        path = directory / name
        if Path(name).name != name or path.is_symlink() or sha(path) != digest:
            raise ValueError('release material hash mismatch: ' + Path(name).name)
    print('RELEASE_MATERIALS_OK')
    return data


def tunnel_info():
    pid = int(property_value(TUNNEL, 'MainPID'))
    if pid <= 0 or property_value(TUNNEL, 'ActiveState') != 'active':
        raise ValueError('Quick Tunnel is not running')
    log = subprocess.run(['journalctl', '-u', TUNNEL, '-b', '_PID=' + str(pid),
                          '--no-pager', '-o', 'cat'], check=True, capture_output=True, text=True).stdout
    urls = re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', log)
    if not urls:
        raise ValueError('current tunnel process has no Endpoint in its journal')
    return {'pid': pid, 'endpoint': urls[-1]}


def health(key, expected_dataset, wait_seconds=180):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request('http://127.0.0.1:9001/healthz', headers={
        'Authorization': 'Bearer ' + key, 'Accept': 'application/json',
    })
    deadline = time.monotonic() + wait_seconds
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            with opener.open(request, timeout=3) as response:
                body = json.load(response)
            if body != {'status': 'ready', 'protocol_version': '2.0', 'dataset_id': expected_dataset}:
                raise ValueError('local health has unexpected protocol or dataset')
            print('LOCAL_HEALTH_OK dataset_id=' + expected_dataset)
            return body
        except urllib.error.HTTPError as exc:
            if exc.code != 503:
                raise ValueError('local health HTTP error: ' + str(exc.code)) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        if attempt % 10 == 0:
            print('Waiting for model API readiness...', flush=True)
        time.sleep(2)
    raise ValueError('model API did not become ready within 180 seconds')


def verify_git_sources(project, release):
    if len(release['inference_git_files']) != 55:
        raise ValueError('expected 55 Git-pinned inference files')
    for relative, digest in release['inference_git_files'].items():
        path = (project / relative).resolve()
        if not path.is_relative_to(project) or sha(path) != digest:
            raise ValueError('deployed inference differs from Git release: ' + relative)
    print('GIT_INFERENCE_FILES_OK: 55/55')


def prepare(project, directory, package, release, checker):
    if (directory / 'prepared.json').exists() or (directory / 'FINAL-FREEZE.json').exists():
        raise ValueError('preparation already exists; continue the next guide section instead of repeating prepare')
    verify_git_sources(project, release)
    manifests = [checker.verify_manifest(project, directory, name) for name in checker.BASELINES]
    if not all(row['passed'] for row in manifests):
        raise ValueError('registration files differ; stop before changing services')
    checker.active_service(project, UNIT)
    pid, argv, key = process_info()
    if any(value.startswith('--') and value.partition('=')[0] not in
           {'--package', '--config', '--host', '--port', '--timeout'} for value in argv):
        raise ValueError('unexpected model service arguments')
    old_package = package_argument(argv)[2]
    if not Path(old_package).is_absolute():
        old_package = str(project / old_package)
    if Path(old_package).resolve() == package:
        raise ValueError('formal package is already active; do not prepare another cutover')
    health(key, 'rsu-dev100-v2', wait_seconds=10)
    from competition_api.assets import AssetStore
    assets = AssetStore(package)
    if assets.dataset_id != DATASET or len(assets.entries) != release['formal_asset_count']:
        raise ValueError('formal package dataset_id or asset count mismatch')
    if sha(package / 'manifest.json') != release['formal_manifest_sha256']:
        raise ValueError('formal manifest differs from the verified Windows package')
    print('Verifying every formal image SHA-256...', flush=True)
    assets.verify_all()
    print('FORMAL_PACKAGE_VERIFIED assets=' + str(len(assets.entries)))
    tunnel = tunnel_info()
    if tunnel['endpoint'] != release['endpoint']:
        raise ValueError('Endpoint differs from the website-verified release address; stop and report')
    marker = project / 'competition_api/validation/diagnostics.enabled'
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise ValueError('invalid diagnostic marker')
    disabled = marker.is_file()
    if disabled:
        marker.replace(directory / 'diagnostics.enabled.before-freeze')
    print('DIAGNOSTICS_DISABLED')
    updated_argv = replace_package(argv, package)
    override = '[Service]\nExecStart=\nExecStart=' + ' '.join(map(systemd_word, updated_argv)) + '\n'
    (directory / '90-starvision-formal800.conf').write_text(override, encoding='utf-8', newline='\n')
    prepared = {
        'prepared_at_utc': datetime.now(timezone.utc).isoformat(), 'git_commit': release['git_commit'],
        'project': str(project), 'package': str(package), 'old_package': old_package,
        'previous_model_pid': pid, 'expected_argv': updated_argv, 'tunnel': tunnel,
        'key_sha256': hashlib.sha256(key.encode()).hexdigest(), 'env_file_sha256': sha(ENV_FILE),
        'override_sha256': sha(directory / '90-starvision-formal800.conf'),
        'diagnostics_were_enabled': disabled,
    }
    with (directory / 'prepared.json').open('x', encoding='utf-8') as stream:
        json.dump(prepared, stream, indent=2, ensure_ascii=False)
    print('FORMAL_PACKAGE=' + str(package))
    print('FORMAL_CUTOVER_PREPARED')


def record(project, directory, release, checker):
    if (directory / 'FINAL-FREEZE.json').exists():
        raise ValueError('final freeze already exists; preserve it and do not repeat cutover')
    prepared = json.loads((directory / 'prepared.json').read_text(encoding='utf-8'))
    if prepared['project'] != str(project) or prepared['git_commit'] != release['git_commit']:
        raise ValueError('preparation does not match this release')
    package = Path(prepared['package'])
    checker.active_service(project, UNIT)
    pid, argv, key = process_info()
    if pid == prepared['previous_model_pid'] or argv != prepared['expected_argv']:
        raise ValueError('model API has not restarted with the prepared package-only command')
    if hashlib.sha256(key.encode()).hexdigest() != prepared['key_sha256'] or sha(ENV_FILE) != prepared['env_file_sha256']:
        raise ValueError('model API key or environment file changed during cutover')
    override = Path('/etc/systemd/system/starvision-eval.service.d/90-starvision-formal800.conf')
    if sha(override) != prepared['override_sha256']:
        raise ValueError('installed formal override differs from the prepared command')
    marker = project / 'competition_api/validation/diagnostics.enabled'
    if marker.exists() or marker.is_symlink():
        raise ValueError('diagnostic capture must remain disabled for the formal release')
    health_result = health(key, DATASET)
    tunnel = tunnel_info()
    if tunnel != prepared['tunnel']:
        raise ValueError('Quick Tunnel changed during package cutover')
    env = dict(os.environ)
    env['MODEL_API_KEY'] = key
    for name in list(env):
        if name.lower() in {'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}:
            env.pop(name)
    # Run only synthetic protocol requests, never start an organizer test.
    print('Checking public protocol with all synthetic answer types...', flush=True)
    probe = subprocess.run([sys.executable, '-B', '-m', 'competition_api', 'check',
                            '--origin', tunnel['endpoint'], '--package', str(package), '--all-types'],
                           cwd=project, env=env, capture_output=True, text=True)
    if probe.returncode != 0:
        print('PUBLIC_CHECK_FAILED; exception output is stored locally with credentials redacted')
        output = (probe.stdout + probe.stderr).replace(key, '<REDACTED>')
        (directory / 'public-check-failed.txt').write_text(output, encoding='utf-8')
        raise ValueError('public formal-package check failed; preserve the output and do not start formal tests')
    if probe.stdout.count('PREDICT_OK type=') != 8 or 'HEALTH_OK' not in probe.stdout:
        raise ValueError('public probe did not complete eight synthetic predictions')
    print(probe.stdout.replace(key, '<REDACTED>').strip())
    (directory / 'public-check.txt').write_text(probe.stdout.replace(key, '<REDACTED>'), encoding='utf-8')
    check = subprocess.run([sys.executable, '-B', str(directory / 'check_registration.py'),
                            '--project', str(project), '--check-service', UNIT],
                           cwd=project, capture_output=True, text=True)
    print(check.stdout.replace(key, '<REDACTED>').strip())
    if check.returncode != 0:
        raise ValueError('final registration audit failed; do not declare the version frozen')
    audit_path = next((line.partition('=')[2] for line in check.stdout.splitlines()
                       if line.startswith('AUDIT_REPORT=')), None)
    if not audit_path or Path(audit_path).parent.resolve() != directory:
        raise ValueError('missing final registration audit')
    verify_git_sources(project, release)
    if sha(package / 'manifest.json') != release['formal_manifest_sha256']:
        raise ValueError('formal manifest changed during cutover')
    if process_info()[0] != pid or tunnel_info() != tunnel:
        raise ValueError('service process changed during the final check')
    from importlib.metadata import distributions
    packages = sorted({(item.metadata['Name'], item.version) for item in distributions() if item.metadata.get('Name')})
    snapshot = {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'git_commit': release['git_commit'],
        'repository': release['repository'], 'inference_identity_scope': '55 Git-pinned inference source/config/model-support files',
        'weight_manifest_sha256': checker.BASELINES['participating-weights.SHA256SUMS.txt'][0],
        'source_config_manifest_sha256': checker.BASELINES['inference-source-config.SHA256SUMS.txt'][0],
        'registration_audit': str(audit_path), 'registration_audit_sha256': sha(audit_path),
        'dataset_id': DATASET, 'asset_count': release['formal_asset_count'], 'package': str(package),
        'dataset_manifest_sha256': release['formal_manifest_sha256'],
        'endpoint': tunnel['endpoint'], 'tunnel_pid': tunnel['pid'], 'model_pid': pid,
        'model_argv': argv, 'python': sys.executable, 'python_version': sys.version,
        'python_packages': packages, 'health': health_result, 'synthetic_predictions_passed': 8,
        'env_file_sha256': prepared['env_file_sha256'], 'key_sha256': prepared['key_sha256'],
        'formal_override_sha256': sha(override), 'diagnostics_enabled': False,
        'passed': True,
    }
    target = directory / 'FINAL-FREEZE.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(snapshot, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    target.chmod(0o400)
    (directory / 'FINAL-FREEZE.json.sha256').write_text(sha(target) + '  FINAL-FREEZE.json\n', encoding='utf-8')
    print('TUNNEL_PROCESS_UNCHANGED')
    print('MODEL_API_KEY_UNCHANGED')
    print('GIT_COMMIT=' + release['git_commit'])
    print('MODEL_API_PACKAGE=' + str(package))
    print('ENDPOINT=' + tunnel['endpoint'])
    print('FREEZE_RECORD=' + str(target))
    print('FORMAL_RELEASE_FREEZE_PASSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'record'])
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--package', help='optional explicit package root; otherwise search two known locations')
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise SystemExit('Linux deployment only')
    os.umask(0o077)
    project = args.project.resolve(strict=True)
    os.chdir(project)
    sys.path.insert(0, str(project))
    directory = Path(__file__).resolve().parent
    try:
        release = release_info(directory)
        checker = load_checker(directory)
        if args.command == 'prepare':
            prepare(project, directory, locate_package(args.package), release, checker)
        else:
            record(project, directory, release, checker)
    except Exception as exc:
        print('FORMAL_FREEZE_FAILED: ' + type(exc).__name__)
        if isinstance(exc, ValueError):
            print(str(exc))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
