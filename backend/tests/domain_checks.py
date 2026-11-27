"""Domain checks for densitometer-swap route calibration.

Runs standalone (no pytest needed):

    PYTHONPATH=backend python backend/tests/domain_checks.py
"""

import sys

from src.domain.calibration import (
    OD_FEATURES,
    atomic_switch,
    blind_check,
    build_route,
    fit_segments,
    prepare_calibration,
    resolve_routes,
    validate_calibration,
)
from src.domain.forest import build_forest, score_readings
from src.domain.inputs import normalize_rows, split_rows
from src.domain.project import analyze, demo_rows
from src.domain.thresholds import sensitivity

NEW = 'M-NEW'
MID = 'M-MID'
OLD = 'M-OLD'
GREEN = {'base_fog_od': (0.92, 0.02), 'mid_density_od': (1.05, -0.03), 'density_spread_od': (0.88, 0.008)}
MID_DIST = {'base_fog_od': (0.97, 0.01), 'mid_density_od': (1.0, 0.02), 'density_spread_od': (0.93, 0.004)}
WRONG = {'base_fog_od': (1.2, -0.02), 'mid_density_od': (0.85, 0.15), 'density_spread_od': (1.1, -0.02)}


def od(row):
    return {key: row[key] for key in OD_FEATURES}


def read(reading, distortion):
    return {key: distortion[key][0] * reading[key] + distortion[key][1] for key in OD_FEATURES}


def bridge(strip_id, source, target):
    return {'strip_key': strip_id, 'from_od': source, 'to_od': target}


def segment(seg_id, source, target, batch, signed_at, bridges):
    return {'id': seg_id, 'from_meter': source, 'to_meter': target, 'sign_batch': batch,
            'signed_at': signed_at, 'bridges': bridges}


def environment():
    rows = demo_rows()
    groups = split_rows(normalize_rows(rows))
    forest = build_forest(groups['reference_fit'])
    bands = sensitivity(score_readings(forest, groups['reference_cal']), {}, 10)
    return rows, groups, forest, bands


def calibration_payload(groups, segments, blind_source='shift'):
    ref = groups['reference_fit'][:16]
    blind_rows = groups[blind_source]
    blind = [
        {'strip_key': row['id'],
         'bath': {'temp_c': row['temp_c'], 'conductivity_us_cm': row['conductivity_us_cm']},
         'from_od': read(od(row), GREEN), 'to_od': od(row)}
        for row in blind_rows
    ]
    return {'legacy_meter': OLD, 'shift_meter': NEW, 'segments': segments, 'blind_strips': blind}, ref


def check_baseline_unchanged():
    result = analyze(demo_rows(), {})
    assert result['metrics']['当前分数阈值'] == 0.545243
    assert result['metrics']['当班越阈条数'] == 6
    assert 'calibration' not in result


def check_identity_meter():
    rows, groups, forest, bands = environment()
    payload = {'legacy_meter': OLD, 'shift_meter': OLD, 'segments': [], 'blind_strips': [
        {'strip_key': groups['shift'][0]['id'],
         'bath': {'temp_c': groups['shift'][0]['temp_c'], 'conductivity_us_cm': groups['shift'][0]['conductivity_us_cm']},
         'from_od': od(groups['shift'][0]), 'to_od': od(groups['shift'][0])}
    ]}
    converted, record = prepare_calibration(payload, forest, [0.5], 10, groups['shift'])
    assert record['mode'] == 'identity'
    assert len(converted) == len(groups['shift'])


def check_single_segment_restores_shift_hits():
    rows, groups, forest, bands = environment()
    ref = groups['reference_fit'][:16]
    seg = segment('NEW-OLD', NEW, OLD, 1, '2026-11-24 10:00',
                  [bridge(row['id'], read(od(row), GREEN), od(row)) for row in ref])
    payload, _ = calibration_payload(groups, [seg])
    # Feed the shift file with new-machine readings; analysis must fold them back.
    shift_new = [{**row, **read(od(row), GREEN)} for row in rows if row['split'] == 'shift']
    converted = [row for row in rows if row['split'] != 'shift'] + shift_new
    result = analyze(converted, {}, payload)
    assert result['calibration']['mode'] == 'converted'
    assert result['calibration']['used_route']['meters'] == [NEW, OLD]
    assert len(result['calibration']['used_route']['blind_batch']) == 24
    assert result['metrics']['当班越阈条数'] == 6


def check_multihop_route():
    rows, groups, forest, bands = environment()
    ref = groups['reference_fit'][:16]
    truth = [od(row) for row in ref]
    newb = [read(t, GREEN) for t in truth]
    midb = [read(t, MID_DIST) for t in truth]
    seg_a = segment('A', NEW, MID, 1, '2026-11-24 09:00', [bridge(ref[i]['id'], newb[i], midb[i]) for i in range(16)])
    seg_b = segment('B', MID, OLD, 1, '2026-11-24 09:30', [bridge(ref[i]['id'], midb[i], truth[i]) for i in range(16)])
    payload, _ = calibration_payload(groups, [seg_a, seg_b])
    segments = fit_segments(validate_calibration(payload)['segments'])
    final, deferred = resolve_routes(segments, validate_calibration(payload)['blind_strips'], NEW, OLD, forest, bands)
    passing = [entry for entry in final if entry['check'].passed]
    assert any(entry['route'].meters == [NEW, MID, OLD] for entry in passing)
    assert not deferred


def check_holdout_isolation():
    rows, groups, forest, bands = environment()
    ref = groups['reference_fit'][:4]
    seg = segment('S', NEW, OLD, 1, '2026-11-24 09:00',
                  [bridge(row['id'], read(od(row), GREEN), od(row)) for row in ref])
    blind = [{'strip_key': row['id'],
              'bath': {'temp_c': row['temp_c'], 'conductivity_us_cm': row['conductivity_us_cm']},
              'from_od': read(od(row), GREEN), 'to_od': od(row)} for row in groups['shift']]
    blind[0] = dict(blind[0], strip_key=ref[0]['id'])
    config = validate_calibration({'legacy_meter': OLD, 'shift_meter': NEW, 'segments': [seg], 'blind_strips': blind})
    fitted = {s.id: s for s in fit_segments(config['segments'])}['S']
    route = build_route([('S', True)], [NEW, OLD], {fitted.id: fitted})
    check = blind_check(route, config['blind_strips'], forest, bands)
    assert not check.passed
    assert '参与了沿途某段换算拟合' in check.reason


def check_concurrent_deferral():
    rows, groups, forest, bands = environment()
    ref = groups['reference_fit'][:16]
    truth = [od(row) for row in ref]
    newb = [read(t, GREEN) for t in truth]
    midb = [read(t, MID_DIST) for t in truth]
    wrongb = [read(m, WRONG) for m in midb]
    seg_d = segment('D', NEW, OLD, 1, '2026-11-23 10:00', [bridge(ref[i]['id'], newb[i], truth[i]) for i in range(16)])
    seg_a = segment('A', NEW, MID, 2, '2026-11-24 09:00', [bridge(ref[i]['id'], newb[i], midb[i]) for i in range(16)])
    seg_b = segment('B', MID, OLD, 2, '2026-11-24 09:40', [bridge(ref[i]['id'], midb[i], wrongb[i]) for i in range(16)])
    payload, _ = calibration_payload(groups, [seg_d, seg_a, seg_b])
    config = validate_calibration(payload)
    final, deferred = resolve_routes(fit_segments(config['segments']), config['blind_strips'], NEW, OLD, forest, bands)
    assert 'B' in deferred, deferred
    assert any(entry['check'].passed for entry in final)


def check_atomic_switch_failure_keeps_previous():
    def activate(_route):
        raise ValueError('换算后读数越出范围')
    outcome = atomic_switch('旧版', object(), activate)
    assert outcome.active == '旧版'
    assert not outcome.switched
    assert '保留旧版' in outcome.reason


def check_blind_failure_falls_back():
    rows, groups, forest, bands = environment()
    ref = groups['reference_fit'][:16]
    seg = segment('NEW-OLD', NEW, OLD, 1, '2026-11-24 10:00',
                  [bridge(row['id'], read(od(row), GREEN), od(row)) for row in ref])
    payload, _ = calibration_payload(groups, [seg])
    good = payload['blind_strips'][2]
    bad = dict(good, to_od={'base_fog_od': 0.6, 'mid_density_od': 2.5, 'density_spread_od': 0.3})
    payload['blind_strips'][2] = bad
    shift_new = [{**row, **read(od(row), GREEN)} for row in rows if row['split'] == 'shift']
    converted = [row for row in rows if row['split'] != 'shift'] + shift_new
    result = analyze(converted, {}, payload)
    assert result['calibration']['mode'] == 'fallback'
    assert result['calibration']['used_route'] is None
    assert result['calibration']['blind_batch']  # retained for review
    assert len(result['calibration']['blind_batch']) == len(groups['shift'])
    assert result['calibration']['switch']['switched'] is False


CHECKS = [
    check_baseline_unchanged,
    check_identity_meter,
    check_single_segment_restores_shift_hits,
    check_multihop_route,
    check_holdout_isolation,
    check_concurrent_deferral,
    check_atomic_switch_failure_keeps_previous,
    check_blind_failure_falls_back,
]


def main():
    failures = 0
    for check in CHECKS:
        try:
            check()
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f'FAIL {check.__name__}: {error}')
        else:
            print(f'ok   {check.__name__}')
    if failures:
        raise SystemExit(f'{failures} 项领域验收未通过')
    print(f'全部 {len(CHECKS)} 项领域验收通过')


if __name__ == '__main__':
    main()
