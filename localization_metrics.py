"""Detailed validation of a saved FrameTCN model, without retraining."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def predict_validation(folder, data_dir, model_class):
    checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    settings = checkpoint['settings']
    with (data_dir / 'manifest.jsonl').open(encoding='utf-8-sig') as manifest:
        rows = [r for r in map(json.loads, manifest)
                if r['split'] == 'train' and r['fold'] == settings['validation_fold']]
    if not rows:
        raise ValueError('Проверочный фолд пуст.')
    return predict_rows(rows, data_dir, model_class, checkpoint), checkpoint


def predict_rows(rows, data_dir, model_class, checkpoint):
    settings = checkpoint['settings']
    dims = tuple(checkpoint['feature_dims'])
    model = model_class(dims, settings['channels'], settings['dilations'], settings['dropout']).eval()
    model.load_state_dict(checkpoint['model_state'])
    mean, std = checkpoint['mean'].numpy(), checkpoint['std'].numpy()

    def read(row):
        parts = []
        for group in settings['feature_groups']:
            with np.load(data_dir / row[f'{group}_path'], allow_pickle=False) as block:
                parts.append(block['X'])
        with np.load(data_dir / row['labels_path'], allow_pickle=False) as labels:
            y, valid, starts, ends = (labels[key] for key in ('y', 'label_valid', 'start_sample', 'end_sample'))
        if any(part.shape != (len(y), dim) for part, dim in zip(parts, dims, strict=True)):
            raise ValueError(f"Размеры признаков не совпадают для {row['sample_id']}")
        x = (np.concatenate(parts, axis=1) - mean) / std
        return x, dict(y=y.astype(bool), valid=valid.astype(bool), starts=starts, ends=ends,
                       truths=row['fake_intervals_samples'], sample_rate=row['sample_rate'],
                       sample_type=row['sample_type'])

    batch_size = settings['batch_size']
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(rows), batch_size):
            batch = [read(row) for row in rows[i:i + batch_size]]
            length = max(len(x) for x, _ in batch)
            x_batch = torch.zeros(len(batch), length, sum(dims))
            mask = torch.zeros((len(batch), length), dtype=torch.bool)
            for j, (x, _) in enumerate(batch):
                x_batch[j, :len(x)] = torch.from_numpy(x)
                mask[j, :len(x)] = True
            scores = model(x_batch, mask).sigmoid().numpy()
            for j, (x, example) in enumerate(batch):
                predictions.append(dict(example, scores=scores[j, :len(x)].copy()))
    return predictions


def _fraction(n, d):
    return n / d if d else None


def _confusion(y, p) -> dict[str, Any]:
    tp = int(np.count_nonzero(y & p))
    tn = int(np.count_nonzero(~y & ~p))
    fp = int(np.count_nonzero(~y & p))
    fn = int(np.count_nonzero(y & ~p))
    recall = _fraction(tp, tp + fn)
    specificity = _fraction(tn, tn + fp)
    balanced = (recall + specificity) / 2 if recall is not None and specificity is not None else None
    return dict(matrix=dict(tp=tp, tn=tn, fp=fp, fn=fn), accuracy=_fraction(tp + tn, len(y)),
                precision=_fraction(tp, tp + fp), recall=recall, specificity=specificity,
                balanced_accuracy=balanced, f1=_fraction(2 * tp, 2 * tp + fp + fn))


def _intervals(example, threshold):
    # For temporal boundaries we use the full score grid and the exact sample bounds.
    flags = example['scores'] >= threshold
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return [(int(example['starts'][i]), int(example['ends'][j - 1]))
            for i, j in zip(edges[::2], edges[1::2])]


def _iou(first, second):
    a, b = first
    c, d = second
    overlap = max(0, min(b, d) - max(a, c))
    return overlap / (b - a + d - c - overlap)


def _interval_metrics(examples, threshold, minimum_ms, match_iou) -> dict[str, Any]:
    found = truth_total = extra = false_alarms = negative = 0
    by_type = {}
    boundary_errors = []
    longest_false_runs = []
    for example in examples:
        rate = example['sample_rate']
        predicted = [(a, b) for a, b in _intervals(example, threshold)
                     if (b - a) * 1000 >= minimum_ms * rate]
        truths = example['truths']
        if not truths:
            counts = by_type.setdefault(example['sample_type'], dict(alarms=0, total=0))
            counts['total'] += 1
            counts['alarms'] += int(bool(predicted))
            negative += 1
            false_alarms += int(bool(predicted))
            extra += len(predicted)
            if predicted:
                longest_false_runs.append(max(b - a for a, b in predicted) * 1000 / rate)
            continue
        if len(truths) != 1:
            raise ValueError('В этом датасете ожидается не более одной вставки на запись.')
        truth_total += 1
        truth = truths[0]
        best = max(predicted, key=lambda item: _iou(item, truth), default=None)
        matched = best is not None and _iou(best, truth) >= match_iou
        found += int(matched)
        extra += len(predicted) - int(matched)
        if best is not None and matched:
            boundary_errors.append([abs(a - b) * 1000 / rate for a, b in zip(truth, best)])
    medians = np.median(boundary_errors, axis=0).tolist() if boundary_errors else [None, None]
    return dict(minimum_ms=minimum_ms, found=found, missed=truth_total - found,
                truth_total=truth_total, unmatched_predictions=extra,
                false_alarm_records=false_alarms, negative_records=negative, false_alarms_by_type=by_type,
                median_start_error_ms=medians[0], median_end_error_ms=medians[1],
                longest_false_runs_ms=sorted(longest_false_runs))


def calculate_localization_metrics(examples, threshold, minimum_durations=(0, 100, 200)) -> dict[str, Any]:
    y = np.concatenate([e['y'][e['valid']] for e in examples])
    p = np.concatenate([e['scores'][e['valid']] for e in examples])
    flags = p >= threshold
    frame = _confusion(y, flags)
    frame['always_real'] = _confusion(y, np.zeros_like(flags))
    both_classes = len(np.unique(y)) == 2
    frame['average_precision'] = float(average_precision_score(y, p)) if both_classes else None
    frame['roc_auc'] = float(roc_auc_score(y, p)) if both_classes else None
    match_iou = 0.5
    return dict(threshold=threshold, match_iou=match_iou, frame=frame,
                durations=[_interval_metrics(examples, threshold, ms, match_iou) for ms in minimum_durations])


def _format(value, fmt):
    return '—' if value is None else format(value, fmt)


def save_localization_report(folder, result, *, heading='## Расширенная оценка', intro=None):
    md_path, json_path = folder / 'report.md', folder / 'metrics.json'
    saved = json.loads(json_path.read_text(encoding='utf-8'))
    saved['localization'] = result
    output = json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    base = md_path.read_text(encoding='utf-8').split('\n' + heading, 1)[0].rstrip()
    frame = result['frame']
    m = frame['matrix']
    if intro is None:
        intro = (f"Сохранённые веса лучшей эпохи, проверочный фолд {saved.get('settings', {}).get('validation_fold', '—')} внутри train. "
                 'Отдельный test не использовался.')
    lines = [heading, '', intro,
             f"Порог оценки кадра: `{result['threshold']}`. Положительный класс — синтетическая речь.",
             '', '### Кадры', '',
             'Кадры с `label_valid=False` исключены.', '',
             '| На самом деле ↓ / По мнению модели → | Синтетическая речь | Настоящая речь |',
             '|---|---:|---:|',
             f"| Синтетическая речь | TP: {m['tp']} | FN: {m['fn']} |",
             f"| Настоящая речь | FP: {m['fp']} | TN: {m['tn']} |", '',
             '| Метрика | FrameTCN | Если всегда отвечать «настоящая речь» |', '|---|---:|---:|']
    for name in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'specificity', 'f1'):
        lines.append(f"| {name} | {_format(frame[name], '.1%')} | {_format(frame['always_real'][name], '.1%')} |")
    lines += ['', f"Без фиксированного порога: AP — {_format(frame['average_precision'], '.4f')}, ROC AUC — {_format(frame['roc_auc'], '.4f')}.",
              '', '### Вставки и ложные тревоги', '',
              f"Соседние кадры выше или на пороге объединяются в интервалы по временной разметке. Вставка найдена, если один интервал имеет IoU ≥ {result['match_iou']} с размеченной вставкой.",
              'Ложная тревога — запись без синтетики, где остался хотя бы один такой интервал. Это не общая точность.', '',
              '| Минимальная длительность | Найдено вставок | Пропущено | Лишних интервалов | Ложных тревог на записях | Оригиналы | Настоящие склейки | Медианная ошибка начала / конца, мс |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['durations']:
        groups = row['false_alarms_by_type']
        counts = ['—' if key not in groups else f"{groups[key]['alarms']} из {groups[key]['total']}"
                  for key in ('BONAFIDE', 'REAL_SPLICE')]
        duration = f"от {row['minimum_ms']} мс" if row['minimum_ms'] else 'без фильтра'
        start = _format(row['median_start_error_ms'], '.0f')
        end = _format(row['median_end_error_ms'], '.0f')
        lines.append(f"| {duration} | {row['found']} из {row['truth_total']} | {row['missed']} | "
                     f"{row['unmatched_predictions']} | {row['false_alarm_records']} из {row['negative_records']} | "
                     f"{counts[0]} | {counts[1]} | {start} / {end} |")
    durations = result['durations'][0]['longest_false_runs_ms']
    if durations:
        lines += ['', f"Длительность самой длинной ложной отметки в каждой записи с тревогой (мс): {', '.join(format(ms, 'g') for ms in durations)}."]
    note = ('Варианты фильтра заданы до просмотра test; ни порог, ни веса по нему не подбирались.'
            if result.get('split') == 'test' else
            'Фильтры длительности сравниваются на проверочных данных и не считаются окончательно выбранными.')
    lines += ['', 'Ошибки границ считаются только для найденных вставок. ' + note]
    md_path.write_text(base + '\n\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    json_path.write_text(output, encoding='utf-8')


def update_validation_report(folder, data_dir, model_class):
    folder, data_dir = Path(folder), Path(data_dir)
    examples, checkpoint = predict_validation(folder, data_dir, model_class)
    result = calculate_localization_metrics(examples, checkpoint['settings']['threshold'])
    result.update(split='train', validation_fold=checkpoint['settings']['validation_fold'],
                  epoch=checkpoint['best_epoch'], examples=len(examples), test_used=False)
    save_localization_report(folder, result)
    return result
