"""Densitometer replacement: route calibration back to the legacy meter.

A densitometer swap means the current shift is read on a new machine while the
frozen IsolationForest and its threshold were trained on the legacy machine's
optical-density scale.  The readings must therefore be folded back onto the
legacy scale before the old forest judges the tiers.

The chain is built from *segments*: every pair of densitometers that read the
same physical control strip yields a small affine conversion per optical-density
feature (gain and offset).  A *route* is a signed chain of segments that starts at
the shift meter and ends at the legacy meter.  Only routes that pass the blind
check are ever switched on, and the switch is atomic with a fallback to the
previous (legacy) version for the current shift.

Key terms from the operating rule, encoded below:

* 双机读数拟合换算   `fit_segment` fits one segment from the same strip read on
                     two machines.
* 折回旧机           `enumerate_routes` finds signed chains that end at the
                     legacy meter; `compose_transform` folds readings through
                     them.
* 盲验                `blind_check` uses strips read on the start and the end
                     machine of the route and requires the converted and the
                     actual reading to land in the *same tier* strip by strip.
* 留验批隔离          the blind batch may not appear in any segment fitted along
                     the route.
* 两段并发签核        `resolve_routes` defers the later-signed segment when two
                     concurrently signed segments compose a new route that fails
                     the blind check.
* 一次性切换          `atomic_switch` activates a whole route in one step and
                     keeps the old version when the activation fails.
"""

from dataclasses import dataclass, field

import numpy as np

from .forest import score_reading
from .inputs import CODE, FEATURES, TIMESTAMP
from .thresholds import band_tier, sensitivity

OD_FEATURES = ('base_fog_od', 'mid_density_od', 'density_spread_od')
BATH_FEATURES = ('temp_c', 'conductivity_us_cm')
OD_LIMITS = {key: (FEATURES[key][1], FEATURES[key][2]) for key in OD_FEATURES}

# 结构下限：一段换算至少要两点才能定出斜率；盲验按“逐条同档”逐条判定，一条即可成立。
MIN_SEGMENT_BRIDGES = 2
MIN_BLIND_STRIPS = 1
MAX_ROUTE_SEGMENTS = 6

CALIBRATION_KEYS = {'legacy_meter', 'shift_meter', 'segments', 'blind_strips'}
SEGMENT_KEYS = {'id', 'from_meter', 'to_meter', 'sign_batch', 'signed_at', 'bridges'}
BRIDGE_KEYS = {'strip_key', 'from_od', 'to_od'}
BLIND_KEYS = {'strip_key', 'bath', 'from_od', 'to_od'}


# --------------------------------------------------------------------------- #
# Affine conversion per optical-density feature
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Affine:
    slopes: dict
    offsets: dict

    def apply(self, od):
        return {key: self.slopes[key] * od[key] + self.offsets[key] for key in OD_FEATURES}

    def compose_after(self, inner):
        """Return ``self ∘ inner`` (apply ``inner`` first, then ``self``)."""
        return Affine(
            slopes={key: self.slopes[key] * inner.slopes[key] for key in OD_FEATURES},
            offsets={key: self.slopes[key] * inner.offsets[key] + self.offsets[key] for key in OD_FEATURES},
        )

    def inverse(self):
        return Affine(
            slopes={key: 1.0 / self.slopes[key] for key in OD_FEATURES},
            offsets={key: -self.offsets[key] / self.slopes[key] for key in OD_FEATURES},
        )


IDENTITY = Affine(slopes={key: 1.0 for key in OD_FEATURES},
                  offsets={key: 0.0 for key in OD_FEATURES})


@dataclass
class Segment:
    id: str
    from_meter: str
    to_meter: str
    sign_batch: int
    signed_at: str
    transform: Affine
    strip_keys: frozenset


@dataclass
class Route:
    path: list                 # [(segment_id, forward), ...]
    meters: list               # [source, ..., legacy]
    transform: Affine
    segment_ids: frozenset
    bridge_keys: frozenset


@dataclass
class BlindCheck:
    passed: bool
    reason: str
    strips: list = field(default_factory=list)   # per-strip agreement records
    strip_keys: tuple = ()

    @property
    def agreement(self):
        return sum(1 for strip in self.strips if strip['same_tier'])


# --------------------------------------------------------------------------- #
# Validation of the raw request
# --------------------------------------------------------------------------- #
def validate_calibration(raw):
    if not isinstance(raw, dict) or raw.keys() != CALIBRATION_KEYS:
        raise ValueError('路线校准须包含 legacy_meter、shift_meter、segments 与 blind_strips')
    legacy = read_code(raw['legacy_meter'], 'legacy_meter')
    shift = read_code(raw['shift_meter'], 'shift_meter')
    segments = [validate_segment(item, index) for index, item in enumerate(raw['segments'], start=1)]
    if not isinstance(raw['blind_strips'], list) or not raw['blind_strips']:
        raise ValueError('盲验批至少需要 1 条控制条记录')
    blind = [validate_blind(item, index) for index, item in enumerate(raw['blind_strips'], start=1)]
    return {'legacy_meter': legacy, 'shift_meter': shift, 'segments': segments, 'blind_strips': blind}


def validate_segment(raw, index):
    if not isinstance(raw, dict) or raw.keys() != SEGMENT_KEYS:
        raise ValueError(f'第 {index} 段换算须包含 {", ".join(sorted(SEGMENT_KEYS))}')
    item = {
        'id': read_code(raw['id'], f'第 {index} 段编号'),
        'from_meter': read_code(raw['from_meter'], f'第 {index} 段起点密度计'),
        'to_meter': read_code(raw['to_meter'], f'第 {index} 段终点密度计'),
        'sign_batch': read_sign_batch(raw['sign_batch'], index),
        'signed_at': read_timestamp(raw['signed_at'], index),
    }
    if item['from_meter'] == item['to_meter']:
        raise ValueError(f'第 {index} 段的起点和终点密度计不能相同')
    if not isinstance(raw['bridges'], list):
        raise ValueError(f'第 {index} 段须提供双机读数 bridges')
    item['bridges'] = [validate_bridge(bridge, index, order) for order, bridge in enumerate(raw['bridges'], start=1)]
    return item


def validate_bridge(raw, index, order):
    if not isinstance(raw, dict) or raw.keys() != BRIDGE_KEYS:
        raise ValueError(f'第 {index} 段第 {order} 条双机读数须包含 {", ".join(sorted(BRIDGE_KEYS))}')
    return {
        'strip_key': read_code(raw['strip_key'], f'第 {index} 段第 {order} 条编号'),
        'from_od': read_od(raw['from_od'], f'第 {index} 段第 {order} 条起点读数'),
        'to_od': read_od(raw['to_od'], f'第 {index} 段第 {order} 条终点读数'),
    }


def validate_blind(raw, index):
    if not isinstance(raw, dict) or raw.keys() != BLIND_KEYS:
        raise ValueError(f'盲验第 {index} 条须包含 {", ".join(sorted(BLIND_KEYS))}')
    return {
        'strip_key': read_code(raw['strip_key'], f'盲验第 {index} 条编号'),
        'bath': read_bath(raw['bath'], index),
        'from_od': read_od(raw['from_od'], f'盲验第 {index} 条起点读数'),
        'to_od': read_od(raw['to_od'], f'盲验第 {index} 条终点读数'),
    }


def read_code(value, label):
    value = value.strip() if isinstance(value, str) else ''
    if not CODE.fullmatch(value):
        raise ValueError(f'{label}须以字母或数字开头，限 1–48 位字母、数字、连字符或下划线')
    return value


def read_sign_batch(value, index):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'第 {index} 段的签核批次须为不小于 0 的整数')
    return value


def read_timestamp(value, index):
    value = value.strip() if isinstance(value, str) else ''
    if not TIMESTAMP.fullmatch(value):
        raise ValueError(f'第 {index} 段的签核时间须为 YYYY-MM-DD HH:MM')
    return value


def read_od(raw, label):
    if not isinstance(raw, dict) or set(raw.keys()) != set(OD_FEATURES):
        raise ValueError(f'{label}须包含 {", ".join(OD_FEATURES)}')
    result = {}
    for key in OD_FEATURES:
        lower, upper = OD_LIMITS[key]
        number = read_number(raw[key], f'{label}的{FEATURES[key][0]}')
        if not lower <= number <= upper:
            raise ValueError(f'{label}的{FEATURES[key][0]}须为 {lower:g} 至 {upper:g}')
        result[key] = number
    return result


def read_bath(raw, index):
    if not isinstance(raw, dict) or set(raw.keys()) != set(BATH_FEATURES):
        raise ValueError(f'盲验第 {index} 条须包含 {", ".join(BATH_FEATURES)}')
    result = {}
    for key in BATH_FEATURES:
        lower, upper = FEATURES[key][1], FEATURES[key][2]
        number = read_number(raw[key], f'盲验第 {index} 条的{FEATURES[key][0]}')
        if not lower <= number <= upper:
            raise ValueError(f'盲验第 {index} 条的{FEATURES[key][0]}须为 {lower:g} 至 {upper:g}')
        result[key] = number
    return result


def read_number(value, label):
    try:
        number = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float('nan')
    except (ValueError, OverflowError):
        number = float('nan')
    if not np.isfinite(number):
        raise ValueError(f'{label}须为有限数字')
    return number


# --------------------------------------------------------------------------- #
# Fitting one segment from dual-machine readings of the same strips
# --------------------------------------------------------------------------- #
def fit_segment(raw):
    bridges = raw['bridges']
    if len(bridges) < MIN_SEGMENT_BRIDGES:
        raise ValueError(f"第 {raw['id']} 段的双机读数至少需要 {MIN_SEGMENT_BRIDGES} 条，当前 {len(bridges)} 条")
    keys = [bridge['strip_key'] for bridge in bridges]
    if len(set(keys)) != len(keys):
        raise ValueError(f"第 {raw['id']} 段的双机读数编号重复，请按同一控制条各自登记")
    slopes, offsets = {}, {}
    for key in OD_FEATURES:
        x = np.asarray([bridge['from_od'][key] for bridge in bridges], dtype=float)
        y = np.asarray([bridge['to_od'][key] for bridge in bridges], dtype=float)
        if np.ptp(x) == 0:
            # 该读数在双机上都无变化，只能估计平移量。
            slope, offset = 1.0, float(np.mean(y) - np.mean(x))
        else:
            design = np.column_stack([x, np.ones_like(x)])
            (slope, offset), *_ = np.linalg.lstsq(design, y, rcond=None)
            slope, offset = float(slope), float(offset)
            if not np.isfinite(slope) or slope <= 0 or not np.isfinite(offset):
                raise ValueError(f"第 {raw['id']} 段的{FEATURES[key][0]}换算斜率须为正的有限值")
        slopes[key] = float(slope)
        offsets[key] = float(offset)
    return Segment(
        id=raw['id'],
        from_meter=raw['from_meter'],
        to_meter=raw['to_meter'],
        sign_batch=raw['sign_batch'],
        signed_at=raw['signed_at'],
        transform=Affine(slopes=slopes, offsets=offsets),
        strip_keys=frozenset(keys),
    )


def fit_segments(raw_segments):
    return [fit_segment(raw) for raw in raw_segments]


# --------------------------------------------------------------------------- #
# Routes: signed chains that fold back to the legacy meter
# --------------------------------------------------------------------------- #
def enumerate_paths(segments, source, target):
    if source == target:
        return []
    adjacency = {}
    for segment in segments:
        adjacency.setdefault(segment.from_meter, []).append((segment.id, True, segment.to_meter))
        adjacency.setdefault(segment.to_meter, []).append((segment.id, False, segment.from_meter))
    paths = []

    def walk(meter, path, meters, seg_ids):
        if len(path) > MAX_ROUTE_SEGMENTS:
            return
        if meter == target:
            if path:
                paths.append((list(path), list(meters), set(seg_ids)))
            return
        for segment_id, forward, neighbour in sorted(adjacency.get(meter, []), key=lambda item: (item[0], item[1])):
            if neighbour in meters or segment_id in seg_ids:
                continue
            path.append((segment_id, forward))
            meters.append(neighbour)
            seg_ids.add(segment_id)
            walk(neighbour, path, meters, seg_ids)
            seg_ids.discard(segment_id)
            meters.pop()
            path.pop()

    walk(source, [], [source], set())
    return paths


def build_route(path, meters, segments_by_id):
    transform = IDENTITY
    segment_ids = set()
    bridge_keys = set()
    for segment_id, forward in path:
        segment = segments_by_id[segment_id]
        step = segment.transform if forward else segment.transform.inverse()
        # 先经过已累计的换算，再叠加本段。
        transform = step.compose_after(transform)
        segment_ids.add(segment_id)
        bridge_keys.update(segment.strip_keys)
    return Route(path=path, meters=meters, transform=transform,
                 segment_ids=frozenset(segment_ids), bridge_keys=frozenset(bridge_keys))


# --------------------------------------------------------------------------- #
# Blind check: start and end machine readings of the same strips
# --------------------------------------------------------------------------- #
def blind_check(route, blind_strips, forest, bands):
    if len(blind_strips) < MIN_BLIND_STRIPS:
        return BlindCheck(False, f'盲验批至少需要 {MIN_BLIND_STRIPS} 条控制条，当前 {len(blind_strips)} 条')
    blind_keys = {strip['strip_key'] for strip in blind_strips}
    if len(blind_keys) != len(blind_strips):
        return BlindCheck(False, '盲验批的控制条编号重复')
    overlap = blind_keys & route.bridge_keys
    if overlap:
        # 留验批不参与沿途任何一段拟合：只要重叠，该路线盲验不成立。
        return BlindCheck(False, '留验批的控制条参与了沿途某段换算拟合，盲验不成立：' + '、'.join(sorted(overlap)))
    records = []
    for strip in blind_strips:
        predicted_od = route.transform.apply(strip['from_od'])
        predicted = {**strip['bath'], **predicted_od}
        actual = {**strip['bath'], **strip['to_od']}
        predicted_tier = band_tier(score_reading(forest, predicted), bands)
        actual_tier = band_tier(score_reading(forest, actual), bands)
        records.append({
            'strip_key': strip['strip_key'],
            'predicted_tier': predicted_tier,
            'actual_tier': actual_tier,
            'same_tier': predicted_tier == actual_tier,
        })
    mismatched = [record['strip_key'] for record in records if not record['same_tier']]
    if mismatched:
        return BlindCheck(False, '盲验逐条同档未通过：' + '、'.join(mismatched), records, tuple(sorted(blind_keys)))
    return BlindCheck(True, '盲验逐步同档通过', records, tuple(sorted(blind_keys)))


# --------------------------------------------------------------------------- #
# Concurrent sign-off: defer the later-signed segment of a failing new route
# --------------------------------------------------------------------------- #
def resolve_routes(segments, blind_strips, source, target, forest, bands):
    """Return final routes plus deferred segments after concurrent-sign-off deferral."""
    effective = {segment.id: segment for segment in segments}
    deferred = {}
    while True:
        active = [segment for segment in effective.values() if segment.id not in deferred]
        failing_candidates = []
        for path, meters, _ in enumerate_paths(active, source, target):
            route = build_route(path, meters, effective)
            if not blind_check(route, blind_strips, forest, bands).passed:
                later = later_concurrent(route, effective)
                if later is not None and later.id not in deferred:
                    failing_candidates.append(later)
        if not failing_candidates:
            break
        later = min(failing_candidates, key=lambda segment: (segment.signed_at, segment.id))
        deferred[later.id] = f'两段并发签核拼出未过验的新路线，后签的 {later.id} 暂缓'
    active = [segment for segment in effective.values() if segment.id not in deferred]
    final = []
    for path, meters, _ in enumerate_paths(active, source, target):
        route = build_route(path, meters, effective)
        final.append({'route': route, 'check': blind_check(route, blind_strips, forest, bands)})
    return final, deferred


def later_concurrent(route, segments_by_id):
    """Return the later-signed segment of a concurrent pair on a failing route."""
    groups = {}
    for segment_id in route.segment_ids:
        segment = segments_by_id[segment_id]
        groups.setdefault(segment.sign_batch, []).append(segment)
    later = None
    for group in groups.values():
        if len(group) < 2:
            continue
        latest = max(group, key=lambda segment: (segment.signed_at, segment.id))
        if later is None or (latest.signed_at, latest.id) > (later.signed_at, later.id):
            later = latest
    return later


def choose_route(final_routes):
    passing = [entry for entry in final_routes if entry['check'].passed]
    if not passing:
        return None
    return min(passing, key=lambda entry: (len(entry['route'].path), entry['route'].meters))


# --------------------------------------------------------------------------- #
# Atomic switch with fallback to the previous (legacy) version
# --------------------------------------------------------------------------- #
@dataclass
class SwitchOutcome:
    active: object
    switched: bool
    reason: str


def atomic_switch(previous, candidate, activate):
    if candidate is None:
        return SwitchOutcome(previous, False, '没有通过盲验的可用路线，保留旧版（未换算读数）供当班判档')
    try:
        activated = activate(candidate)
    except ValueError as error:
        return SwitchOutcome(previous, False, f'一次性切换失败，保留旧版（未换算读数）供当班判档：{error}')
    return SwitchOutcome(activated, True, '路线已一次性切换，当班按旧森林和阈值判档')


# --------------------------------------------------------------------------- #
# Orchestration: convert the shift readings and record route + blind batch
# --------------------------------------------------------------------------- #
def apply_transform_to_rows(rows, transform):
    converted = []
    for row in rows:
        readings = transform.apply({key: row[key] for key in OD_FEATURES})
        for key in OD_FEATURES:
            lower, upper = OD_LIMITS[key]
            if not lower <= readings[key] <= upper:
                raise ValueError(f"{row['id']} 换算后的{FEATURES[key][0]}为 {readings[key]:.3f}，超出 {lower:g} 至 {upper:g}")
        converted.append({**row, **readings})
    return converted


def prepare_calibration(raw, forest, calibration_scores, tail_pct, shift_rows):
    config = validate_calibration(raw)
    if config['shift_meter'] == config['legacy_meter']:
        return list(shift_rows), build_record(config, [], {}, None,
                                              SwitchOutcome(None, False, '当班读数已来自旧机，无需换算'))
    segments = fit_segments(config['segments'])
    bands = sensitivity(calibration_scores, {}, tail_pct)  # 阈值只取决于校准组与尾部比例
    final_routes, deferred = resolve_routes(
        segments, config['blind_strips'], config['shift_meter'], config['legacy_meter'], forest, bands)
    chosen = choose_route(final_routes)

    def activate(route):
        return apply_transform_to_rows(shift_rows, route.transform)

    outcome = atomic_switch(None, chosen['route'] if chosen else None, activate)
    converted = outcome.active if outcome.switched else list(shift_rows)
    record = build_record(config, final_routes, deferred, chosen, outcome)
    return converted, record


def build_record(config, final_routes, deferred, chosen, switched):
    if config['shift_meter'] == config['legacy_meter']:
        mode = 'identity'
    elif switched.switched:
        mode = 'converted'
    else:
        mode = 'fallback'
    route_rows = []
    for entry in final_routes:
        route = entry['route']
        route_rows.append({
            'meters': ' → '.join(route.meters),
            'segment_ids': '、'.join(segment_id for segment_id, _ in route.path),
            'blind_strips': len(entry['check'].strips),
            'agreement': entry['check'].agreement,
            'passed': entry['check'].passed,
            'used': chosen is not None and entry['route'] is chosen['route'],
            'deferred': any(segment_id in deferred for segment_id in route.segment_ids),
            'reason': entry['check'].reason,
        })
    if chosen is not None:
        blind = chosen['check'].strips
        blind_ids = list(chosen['check'].strip_keys)
    else:
        # 未切换时留存与盲验批最接近的失败路线明细，便于复核为何没有可用路线。
        best = max(final_routes, key=lambda entry: (entry['check'].agreement, -len(entry['route'].path)), default=None)
        blind = [] if best is None else best['check'].strips
        blind_ids = [] if best is None else list(best['check'].strip_keys)
    return {
        'legacy_meter': config['legacy_meter'],
        'shift_meter': config['shift_meter'],
        'mode': mode,
        'used_route': None if chosen is None else {
            'meters': chosen['route'].meters,
            'segment_ids': [segment_id for segment_id, _ in chosen['route'].path],
            'blind_batch': blind_ids,
        },
        'blind_batch': blind,
        'switch': {'switched': switched.switched, 'reason': switched.reason},
        'deferred': [{'segment_id': segment_id, 'reason': reason} for segment_id, reason in deferred.items()],
        'routes': route_rows,
    }


def calibration_summary(record):
    if record is None:
        return ''
    if record['mode'] == 'identity':
        return '当班读数已来自旧机，直接照旧森林和阈值判档。'
    if record['mode'] == 'fallback':
        return (f"{record['switch']['reason']}；盲验批 {len(record['blind_batch'])} 条已留存备查。"
                f"当班沿用旧版判档。")
    route = record['used_route']
    return (f"当班读数经 {' → '.join(route['meters'])} 折回 {record['legacy_meter']}，"
            f"盲验 {len(route['blind_batch'])} 条逐条同档，照旧森林和阈值判档。")


def result_tables(record):
    if record is None:
        return []
    route_labels = {
        'meters': '密度计路线', 'segment_ids': '所用换算段', 'blind_strips': '盲验条数',
        'agreement': '同档条数', 'passed': '盲验通过', 'used': '当班使用',
        'deferred': '含暂缓段', 'reason': '判定说明',
    }
    blind_labels = {
        'strip_key': '盲验控制条', 'predicted_tier': '换算后档位',
        'actual_tier': '旧机实测档位', 'same_tier': '是否同档',
    }
    return [
        _table('calibration_route', '密度计路线与一次性切换', route_labels, record['routes']),
        _table('calibration_blind', '接回旧机盲验批', blind_labels, record['blind_batch']),
    ]


def _table(key, title, labels, rows):
    return {'key': key, 'title': title, 'columns': list(labels), 'labels': labels, 'rows': rows}
