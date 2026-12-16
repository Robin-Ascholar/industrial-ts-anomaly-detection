"""只读 ZIP/MAT，创建可追溯的逐点标签和隔离划分；不运行任何 CVA 代码。"""
import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .common import ROOT, load_protocol, sha256, write_json

FEATURE_NAMES = [
    'PT312_air_pressure', 'PT401_riser_bottom_pressure', 'PT408_riser_top_pressure',
    'PT403_top_separator_pressure', 'PT501_3phase_separator_pressure',
    'PT401_minus_PT408_pressure', 'VC404_differential_pressure',
    'FT305_air_flow', 'FT104_water_flow', 'FT407_riser_top_flow',
    'LI405_top_separator_level', 'FT406_separator_output_flow',
    'FT407_riser_top_density', 'FT406_separator_output_density', 'FT104_water_density',
    'FT407_riser_top_temperature', 'FT406_separator_output_temperature', 'FT104_water_temperature',
    'LI504_3phase_separator_level', 'VC501_position', 'VC302_position', 'VC101_position',
    'PO1_water_pump_current', 'PT417_2inch_pressure',
]


def interval_labels(n, intervals):
    y = np.zeros(n, dtype=np.int8)
    for start, end in intervals:
        if not 1 <= start <= end <= n:
            raise ValueError(f'Invalid one-based interval {(start, end)} for {n}')
        y[start - 1:end] = 1
    return y


def evo_labels(fault, values):
    """实验操纵记录，不作为输入；不能对所有故障统一用 Evo > 0。"""
    if fault in (1, 2):
        return (values < 90 - 1e-8).astype(np.int8)
    if fault == 3:
        return (values < 100 - 1e-8).astype(np.int8)
    if fault in (4, 5, 6):
        return (values > 1e-8).astype(np.int8)
    raise ValueError(fault)


def read_runs(archive, protocol):
    runs = []
    with zipfile.ZipFile(archive) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            name = info.filename
            if name.startswith('__MACOSX/') or not name.endswith('.mat'):
                continue
            content = loadmat(io.BytesIO(z.read(name)), simplify_cells=True)
            for key in sorted(content):
                if re.fullmatch(r'T[123]', key):
                    x = np.asarray(content[key], dtype=np.float64)
                    y = np.zeros(len(x), dtype=np.int8)
                    runs.append(dict(run_id=key, fault=0, x=x, y=y, y_evo=y.copy(), member=name))
                elif re.fullmatch(r'Set[1-6]_[1-3]', key):
                    fault, index = map(int, key[3:].split('_'))
                    x = np.asarray(content[key], dtype=np.float64)
                    ev = np.asarray(content[f'EvoFault{fault}_{index}']).reshape(-1)
                    y = interval_labels(len(x), protocol['fault_intervals_1based_inclusive'][key])
                    if len(ev) != len(x):
                        raise ValueError(f'Length mismatch: {key}')
                    runs.append(dict(run_id=key, fault=fault, x=x, y=y,
                                     y_evo=evo_labels(fault, ev), member=name))
    if len(runs) != 19:
        raise ValueError(f'Expected 3 normal + 16 faulty runs, got {len(runs)}')
    for r in runs:
        if r['x'].ndim != 2 or r['x'].shape[1] != len(FEATURE_NAMES):
            raise ValueError(f'Unexpected feature shape {r["run_id"]}: {r["x"].shape}')
        if not np.isfinite(r['x']).all():
            raise ValueError(f'Non-finite data requires an explicit cleaning policy: {r["run_id"]}')
    return runs


def segments_for_run(run_id, n, protocol):
    if run_id.startswith('T'):
        return [(protocol['normal_run_roles'][run_id], 0, n)]
    index = int(run_id.split('_')[1])
    if index != 1:
        return [('test', 0, n)]
    spec = protocol['fault_first_run']
    a = int(n * spec['validation_start_fraction'])
    b = int(n * spec['validation_end_fraction'])
    if run_id in protocol.get('fault_validation_fraction_overrides', {}):
        fa, fb = protocol['fault_validation_fraction_overrides'][run_id]
        a, b = int(n * fa), int(n * fb)
    gap = spec['train_validation_purge_seconds']
    parts = [('train', 0, a - gap), ('validation', a, b)]
    if b + gap < n:
        parts.append(('train', b + gap, n))
    return parts


def prepare(output):
    protocol = load_protocol()
    archive = ROOT / protocol['dataset']
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    runs = read_runs(archive, protocol)
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', protocol)
    pieces = {s: [] for s in ('train', 'validation', 'test')}
    audit, segments, mismatches = [], [], []
    for r in runs:
        x, y, ye = r['x'], r['y'], r['y_evo']
        unequal = np.flatnonzero(y != ye)
        audit.append(dict(run_id=r['run_id'], fault=r['fault'], rows=len(x), columns=x.shape[1],
                          nonfinite=int((~np.isfinite(x)).sum()), repeated_rows=int(pd.DataFrame(x).duplicated().sum()),
                          constant_columns=int((np.ptp(x, axis=0) == 0).sum()),
                          paper_anomaly=int(y.sum()), evo_anomaly=int(ye.sum()), label_disagreements=len(unequal),
                          archive_member=r['member']))
        for t in unequal:
            mismatches.append(dict(run_id=r['run_id'], second=int(t + 1), paper=int(y[t]), evo=int(ye[t])))
        for j, (split, start, end) in enumerate(segments_for_run(r['run_id'], len(x), protocol)):
            if end - start <= protocol['common_segment_warmup_seconds']:
                raise ValueError(f'Segment too short: {r["run_id"]}, {start}, {end}')
            segment_id = f'{r["run_id"]}:{start}:{end}'
            segments.append(dict(run_id=r['run_id'], segment_id=segment_id, split=split,
                                 start_second=start + 1, end_second=end, raw_rows=end - start,
                                 evaluated_rows=end - start - protocol['common_segment_warmup_seconds']))
            pieces[split].append(dict(x=x[start:end], y=y[start:end], y_evo=ye[start:end],
                                      fault=np.full(end-start, r['fault'], dtype=np.int8),
                                      run_id=np.full(end-start, r['run_id']),
                                      segment_id=np.full(end-start, segment_id),
                                      second=np.arange(start+1, end+1)))
    for split, parts in pieces.items():
        np.savez_compressed(output / f'{split}.npz', **{
            key: np.concatenate([part[key] for part in parts]) for key in parts[0]
        })
    pd.DataFrame(audit).to_csv(output / 'runs.csv', index=False)
    pd.DataFrame(segments).to_csv(output / 'segments.csv', index=False)
    pd.DataFrame(mismatches, columns=['run_id', 'second', 'paper', 'evo']).to_csv(output / 'label_disagreements.csv', index=False)
    train = next(r['x'] for r in runs if r['run_id'] == 'T1')
    pd.DataFrame(dict(feature=FEATURE_NAMES, mean=train.mean(0), std=train.std(0),
                      min=train.min(0), max=train.max(0))).to_csv(output / 'normal_train_statistics.csv', index=False)
    write_json(output / 'manifest.json', dict(
        date='2026-12-10', archive_sha256=sha256(archive),
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                       [ROOT / 'configs/protocol_v1.json', Path(__file__), ROOT / 'industrial_ad/features.py']},
        artifact_sha256={p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
        feature_names=FEATURE_NAMES, total_runs=len(runs), total_rows=sum(len(r['x']) for r in runs),
        label_disagreements=len(mismatches), missing_setpoints=True,
        cleaning='All values finite. Preserve repeated samples, negative values and transients; no interpolation, row deletion, smoothing or CVA.',
        label_source='Supplied paper, PDF pages 6-7, Tables 4-9. One-based inclusive seconds; EvoFault separately retained, never input.',
    ))
    print(pd.DataFrame(audit).to_string(index=False))
    print('\nSegments:\n' + pd.DataFrame(segments).to_string(index=False))
    print('Prepared:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/data_v1')
    prepare(parser.parse_args().output)
