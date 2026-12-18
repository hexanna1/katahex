"""Run adjacent size groups as one logged selfplay stage.

For example, --split-at 12 16 groups sizes through 12, 13–16, and above 16.
A .split-at file beside the engine config adds boundaries to each fresh plan.
An optional selfplay_games.txt in the run data directory sets the fresh plan's quota.
Sizes and their relative weights come from the engine config and size-key
overrides, applied before grouping.
"""

import argparse
from bisect import bisect_left
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

from run_guard import selfplay_lock
from selfplay_resume import PAUSED, SelfplayDrain, publish_attempt, save_plan


def config_lines(path, files):
    contents = path.read_text()
    files[path] = contents
    for raw in contents.splitlines():
        line = raw.split('#', 1)[0].strip()
        if line.startswith('@include'):
            name = re.split(r'[\s=]+', line, maxsplit=1)[1].strip().strip('\'"')
            included = Path(os.path.abspath(path.parent / name))
            yield from config_lines(included, files)
        else:
            yield raw


def size_settings(lines):
    settings = {}
    for raw in lines:
        line = raw.split('#', 1)[0].strip()
        if '=' in line:
            key, value = line.split('=', 1)
            if key.strip() in ('bSizes', 'bSizeRelProbs'):
                settings[key.strip()] = value.strip().strip('"')
    return settings


def size_groups(settings, games, boundaries):
    if games <= 0:
        raise ValueError('The selfplay game quota must be positive')
    if not settings.get('bSizes') or not settings.get('bSizeRelProbs'):
        raise ValueError('Selfplay config requires bSizes and bSizeRelProbs')
    sizes = settings['bSizes'].split(',')
    weights = settings['bSizeRelProbs'].split(',')
    if len(sizes) != len(weights):
        raise ValueError('bSizes and bSizeRelProbs must have the same number of entries')

    entries = []
    for size_text, weight_text in zip(sizes, weights):
        size_text = size_text.strip()
        weight_text = weight_text.strip()
        if not re.fullmatch(r'[+-]?[0-9]+', size_text):
            raise ValueError(f'Invalid bSizes entry {size_text!r}. Expected an integer')
        size = int(size_text)
        if size < 2:
            raise ValueError(f'Invalid bSizes entry {size_text!r}. Expected at least 2')
        try:
            weight = float(weight_text)
        except ValueError as error:
            raise ValueError(f'Invalid bSizeRelProbs entry {weight_text!r}') from error
        if not 0.0 <= weight <= 1e100 or '_' in weight_text or not weight_text.isascii():
            raise ValueError(f'Invalid bSizeRelProbs entry {weight_text!r}. Expected a number from 0 to 1e100')
        entries.append((size, weight_text, weight))

    # With no positive weights the engine samples the final configured size.
    entries = [entry for entry in entries if entry[2] > 0.0] or entries[-1:]
    boundaries = sorted(boundaries)
    groups = [[] for _ in range(len(boundaries) + 1)]
    for entry in entries:
        groups[bisect_left(boundaries, entry[0])].append(entry)
    groups = [group for group in groups if group]
    total_weight = sum(entry[2] for entry in entries)
    assigned = 0
    cumulative_weight = 0
    result = []
    for index, group in enumerate(groups):
        cumulative_weight += sum(entry[2] for entry in group)
        cumulative_games = games if index == len(groups) - 1 else round(
            games * cumulative_weight / total_weight)
        count = cumulative_games - assigned
        assigned = cumulative_games
        if count:
            text = 'bSizes = ' + ','.join(str(entry[0]) for entry in group) + '\n'
            text += 'bSizeRelProbs = ' + ','.join(entry[1] for entry in group) + '\n'
            result.append((count, text))
    return result


def plan_groups(config, games, board_shape, boundaries, overrides):
    config = Path(os.path.abspath(config))
    split_file = config.with_suffix('.split-at')
    if split_file.is_file():
        boundaries = [*boundaries, *map(int, split_file.read_text().split())]
    files = {}
    settings = size_settings(config_lines(config, files))
    remaining = []
    for pair in overrides.split(','):
        if not pair.strip():
            continue
        key, value = pair.split('=', 1)
        if key.strip() in ('bSizes', 'bSizeRelProbs'):
            settings[key.strip()] = value.strip()
        else:
            remaining.append(pair)
    root = Path(os.path.commonpath([path.parent for path in files]))
    plan = dict(config=str(config.relative_to(root)), groups=size_groups(settings, games, boundaries),
                board_shape=board_shape, overrides=','.join(remaining))
    return {path.relative_to(root): contents for path, contents in files.items()}, plan


def run_groups(engine, models, config, output, games, board_shape, boundaries, overrides,
               resume_dir, run_data, lock_info, *, keep_progress=False):
    new_plan = not resume_dir.exists()
    if new_plan:
        quota = run_data / 'selfplay_games.txt'
        try:
            games = int(quota.read_text())
        except FileNotFoundError:
            pass
        config_files, plan = plan_groups(config, games, board_shape, boundaries, overrides)
        save_plan(resume_dir, models, config_files, plan)
    plan = json.loads((resume_dir / 'plan.json').read_text())
    config = resume_dir / 'config' / plan['config']
    models = resume_dir / 'models'
    drain = SelfplayDrain(run_data)
    groups = plan['groups']
    game_offset = 0
    launched = False
    totals = {'rows': 0, 'batches': 0}
    with tempfile.TemporaryDirectory(prefix='selfplay-groups-') as temporary:
        for index, (count, text) in enumerate(groups):
            completed = 0
            for attempt in resume_dir.glob(f'group-{index}-*'):
                result = publish_attempt(attempt, output)
                if result is None:
                    shutil.rmtree(attempt)
                else:
                    completed += result['completed']
            game_offset += completed
            count -= completed
            if count == 0:
                continue
            attempt = Path(tempfile.mkdtemp(prefix=f'group-{index}-', dir=resume_dir))
            group_config = Path(temporary) / f'group-{index}.cfg'
            group_config.write_text(text)
            command = [str(engine), 'selfplay', '-models-dir', str(models),
                       '-config', str(config), '-config', os.path.relpath(group_config),
                       '-override-config', 'boardShape=' + plan['board_shape'],
                       '-output-dir', str(attempt / 'replay'), '-max-games-total', str(count),
                       '-drain-file', str(attempt / 'drain'), '-result-file', str(attempt / 'result.json')]
            if plan['overrides']:
                command.extend(['-override-config', plan['overrides']])
            current = {'rows': 0, 'batches': 0}
            last_group = index == len(groups) - 1
            first_attempt = not launched
            may_discard_plan = new_plan and first_attempt
            launched = True
            launched_at = time.time()
            engine_ready = False
            # Keep the inherited training lock until the engine stops writing replay.
            with ExitStack() as contexts:
                contexts.enter_context(drain.active(lock_info, attempt))
                try:
                    process = contexts.enter_context(subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, close_fds=False))
                except OSError:
                    if may_discard_plan:
                        contexts.close()
                        shutil.rmtree(resume_dir)
                    raise
                try:
                    for line in process.stdout:
                        if line.rstrip().endswith('Loaded all config stuff, starting self play'):
                            engine_ready = True
                        if 'Self Play Engine starting...' in line:
                            if first_attempt:
                                print(line, end='', flush=True)
                                print(f'Selfplay launch time: {launched_at}', flush=True)
                                print(f'Previously completed games: {game_offset}', flush=True)
                            continue
                        line = re.sub(r'\b(Started|Finished) (\d+) games',
                                      lambda match: f'{match[1]} {int(match[2]) + game_offset} games', line)
                        match = re.search(r'\b(Final )?NN (rows|batches): (\d+)', line)
                        if match:
                            key = match[2]
                            current[key] = int(match[3])
                            if match[1] and not last_group:
                                continue
                            line = line[:match.start(3)] + str(totals[key] + current[key]) + line[match.end(3):]
                        match = re.search(r'\b(Final )?NN avg batch size: (\S+)', line)
                        if match:
                            if match[1] and not last_group:
                                continue
                            batches = totals['batches'] + current['batches']
                            average = (totals['rows'] + current['rows']) / batches if batches else 0
                            line = line[:match.start(2)] + f'{average:.6g}' + line[match.end(2):]
                        print(line, end='', flush=True)
                    status = process.wait()
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                result = publish_attempt(attempt, output)
            if status:
                # The engine flushes its startup message before any game can write replay.
                if may_discard_plan and not engine_ready and result is None:
                    shutil.rmtree(resume_dir)
                return status if status > 0 else 128 - status
            if result is None:
                raise RuntimeError('Selfplay exited without a completion record')
            if result['drained'] or (attempt / 'drain').exists():
                completed = game_offset + result['completed']
                print(f'Finished {completed} games before draining selfplay.', flush=True)
                return PAUSED
            game_offset += count
            for key in totals:
                totals[key] += current[key]
    if not keep_progress:
        # Retire the completed plan before deleting its records.
        with tempfile.TemporaryDirectory(prefix=f'.{resume_dir.name}-', dir=resume_dir.parent) as retired:
            resume_dir.rename(Path(retired) / 'completed')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--models-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--games', type=int, required=True)
    parser.add_argument('--board-shape', required=True, help='Engine boardShape setting')
    parser.add_argument('--override-config', default='', help='Additional engine config overrides')
    parser.add_argument('--split-at', type=int, nargs='*', default=[], metavar='SIZE',
                        help='Upper size boundaries; larger sizes form the final group')
    parser.add_argument('--resume-dir', type=Path, required=True, help='Save the selfplay plan and completed-game counts here')
    parser.add_argument('--run-data', type=Path, required=True, help='Run data directory for a resumable selfplay stage')
    parser.add_argument('--keep-progress', action='store_true', help='Retain completion records for the caller to clear')
    args = parser.parse_args()
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    run_data = args.run_data.resolve()
    with selfplay_lock(run_data) as lock_info:
        return run_groups(args.engine, args.models_dir, args.config, args.output_dir,
                          args.games, args.board_shape, args.split_at, args.override_config,
                          args.resume_dir.resolve(), run_data, lock_info, keep_progress=args.keep_progress)


if __name__ == '__main__':
    raise SystemExit(main())
