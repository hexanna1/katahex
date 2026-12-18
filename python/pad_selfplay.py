#!/usr/bin/env python3
"""Enlarge the storage canvas of a stopped run's selfplay, retaining replay age."""

import argparse
import datetime
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import fcntl
import json
from itertools import islice
import os
from pathlib import Path

import numpy as np


def pad_arrays(arrays, pos_len):
    old_len = arrays['valueTargetsNCHW'].shape[-1]
    if old_len == pos_len:
        return arrays
    old_area, area = old_len * old_len, pos_len * pos_len
    pad = pos_len - old_len
    packed = arrays['binaryInputNCHWPacked']
    inputs = np.unpackbits(packed, axis=2)[:, :, :old_area].reshape(*packed.shape[:2], old_len, old_len)
    inputs = np.pad(inputs, ((0, 0), (0, 0), (0, pad), (0, pad)))
    policy = arrays['policyTargetsNCMove']
    moves = policy[:, :, :-1].reshape(*policy.shape[:2], old_len, old_len)
    moves = np.pad(moves, ((0, 0), (0, 0), (0, pad), (0, pad)))
    return dict(arrays,
                binaryInputNCHWPacked=np.packbits(inputs.reshape(*packed.shape[:2], area), axis=2),
                policyTargetsNCMove=np.concatenate((moves.reshape(*policy.shape[:2], area), policy[:, :, -1:]), axis=2),
                valueTargetsNCHW=np.pad(arrays['valueTargetsNCHW'], ((0, 0), (0, 0), (0, pad), (0, pad))),
                scoreDistrN=np.pad(arrays['scoreDistrN'], ((0, 0), (area - old_area, area - old_area))))


def pad_file(path, pos_len):
    temporary = path.with_name(path.stem + '_pad.npz')
    try:
        stat = path.stat()
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        padded = pad_arrays(arrays, pos_len)
        if padded is arrays:
            return False
        np.savez_compressed(temporary, **padded)
        os.chmod(temporary, stat.st_mode)
        os.utime(temporary, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        os.replace(temporary, path)
    except Exception as error:
        raise RuntimeError(f'Failed to pad {path}') from error
    finally:
        temporary.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Run data directory containing selfplay/')
    parser.add_argument('--pos-len', type=int, required=True, help='New storage canvas width')
    parser.add_argument('--workers', type=int, default=8, help='Number of files to pad concurrently')
    args = parser.parse_args()
    with (args.directory / 'training.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f'Training is running in {args.directory}; stop it before padding replay.') from None
        lock.seek(0)
        previous = lock.read()
        lock.seek(0)
        lock.truncate()
        json.dump(dict(pid=os.getpid(), pgid=os.getpgrp(), source='conversion',
                       started=datetime.datetime.now().astimezone().isoformat(timespec='seconds')), lock)
        lock.flush()
        try:
            pad_directory(args.directory, args.pos_len, args.workers)
        finally:
            lock.seek(0)
            lock.truncate()
            lock.write(previous)
            lock.flush()


def pad_directory(directory, pos_len, worker_count):
    paths = iter(sorted(path for path in (directory / 'selfplay').glob('*/tdata/*.npz') if '_' not in path.name))
    changed = 0
    try:
        with ProcessPoolExecutor(max_workers=worker_count) as workers:
            pending = {workers.submit(pad_file, path, pos_len) for path in islice(paths, worker_count)}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                try:
                    changed += sum(future.result() for future in done)
                except BaseException:
                    for remaining in pending:
                        remaining.cancel()
                    raise
                pending.update(workers.submit(pad_file, path, pos_len) for path in islice(paths, len(done)))
    except BrokenProcessPool as error:
        raise RuntimeError('A padding worker exited unexpectedly; the pool stopped. '
                           'Keep training stopped and rerun the conversion after resolving the worker failure.') from error
    print(f'Padded {changed} selfplay files to {pos_len}×{pos_len}.')


if __name__ == '__main__':
    main()
