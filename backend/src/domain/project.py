from .calibration import BATH_FEATURES, OD_FEATURES, prepare_calibration, result_tables, calibration_summary
from .fixtures import DEMO_NAME, demo_rows
from .forest import build_forest, score_readings
from .inputs import COLUMNS, FIELDS, normalize_rows, split_rows
from .reporting import build_report
from .thresholds import TAIL_SETTING, sensitivity, tail_percentage


OD_SPEC_FIELDS = OD_FEATURES


SPEC = {
    'columns': COLUMNS,
    'fields': FIELDS,
    'settings': [TAIL_SETTING],
    'modules': {'datasets': '控制条台账', 'runs': '暗房筛查', 'results': '换槽回查单', 'reviews': '班组复核'},
    'limitation': '每份台账适用同一显影槽、同一药液配方和同一取样工序。筛查分数供回查排序，原片放行由班组复测和签核决定。',
    'dataset_name': DEMO_NAME,
    'recommendation': '先查严格档仍越阈的换槽批次，按回查单复测槽液和控制条，再交接宽松档观察项。',
    'calibration': {
        'label': '密度计换机接回旧机路线',
        'required': ['legacy_meter', 'shift_meter', 'segments', 'blind_strips'],
        'segment': [
            {'key': 'id', 'label': '换算段编号'},
            {'key': 'from_meter', 'label': '起点密度计'},
            {'key': 'to_meter', 'label': '终点密度计'},
            {'key': 'sign_batch', 'label': '签核批次'},
            {'key': 'signed_at', 'label': '签核时间'},
            {'key': 'bridges', 'label': '同条双机读数', 'fields': list(OD_SPEC_FIELDS)},
        ],
        'blind_strip': [
            {'key': 'strip_key', 'label': '同条控制条编号'},
            {'key': 'bath', 'label': '盲验时槽液读数', 'fields': list(BATH_FEATURES)},
            {'key': 'from_od', 'label': '起点机读数', 'fields': list(OD_SPEC_FIELDS)},
            {'key': 'to_od', 'label': '终点机读数', 'fields': list(OD_SPEC_FIELDS)},
        ],
        'rules': [
            '同一控制条的双机读数按光学密度三项拟合换算，槽温与电导不随密度计变化。',
            '路线是起点为当班机、终点为旧机的有符号段链，读数沿路线折回旧机后照旧森林和阈值判档。',
            '每条接回旧机的路线都用始末两机的同条读数盲验，逐条落在同一档位才算通过。',
            '盲验批的控制条不参与沿途任何一段换算拟合，否则盲验不成立。',
            '两段并发签核拼出未过验的新路线时，后签的一段暂缓，其余段继续判定。',
            '可用路线一次性切换；切换失败或没有可用路线时保留旧版（未换算读数）供当班判档。',
            '运行结果留存所用路线与盲验批；未换算时留存未用路线和失败原因。',
        ],
    },
}


def analyze(rows: list[dict], settings: dict, calibration: dict | None = None) -> dict:
    tail_pct = tail_percentage(settings)
    groups = split_rows(normalize_rows(rows))
    forest = build_forest(groups['reference_fit'])
    calibration_scores = score_readings(forest, groups['reference_cal'])
    bands = sensitivity(calibration_scores, {}, tail_pct)  # 阈值只取决于校准组与尾部比例

    shift_rows = groups['shift']
    if calibration is not None:
        shift_rows, record = prepare_calibration(calibration, forest, calibration_scores, tail_pct, shift_rows)
        groups = {**groups, 'shift': shift_rows}
    else:
        record = None

    shift_scores = {row['id']: float(score) for row, score in zip(groups['shift'], score_readings(forest, groups['shift']))}
    bands = sensitivity(calibration_scores, shift_scores, tail_pct)
    result = build_report(groups, shift_scores, bands)
    if record is not None:
        result['tables'].extend(result_tables(record))
        result['metrics']['接回旧机盲验条数'] = (
            len(record['used_route']['blind_batch']) if record['used_route'] else 0)
        result['summary'] = f"{result['summary']} {calibration_summary(record)}"
        result['calibration'] = record
    return result
