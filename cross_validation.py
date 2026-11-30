"""Five speaker-grouped FrameTCN runs with separate epoch selection and evaluation."""

import json
import math
from datetime import datetime
from statistics import mean, stdev
from typing import Any

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

import localization_metrics


def plan_folds(rows):
    train = [row for row in rows if row['split'] == 'train']
    folds = sorted({row['fold'] for row in train})
    if len(folds) < 3:
        raise ValueError('Нужно минимум три фолда внутри train.')
    for key in ('speaker_id', 'source_id'):
        assigned = {}
        for row in train:
            value, fold = row[key], row['fold']
            if assigned.setdefault(value, fold) != fold:
                raise ValueError(f'{key} {value} встречается в нескольких фолдах train.')

    plan = []
    for index, outer in enumerate(folds):
        inner = folds[(index + 1) % len(folds)]
        fit_folds = [fold for fold in folds if fold not in (outer, inner)]
        plan.append(dict(
            fit_folds=fit_folds, calibration_fold=inner, evaluation_fold=outer,
            fit_rows=[row for row in train if row['fold'] in fit_folds],
            calibration_rows=[row for row in train if row['fold'] == inner],
            evaluation_rows=[row for row in train if row['fold'] == outer],
        ))
    return plan


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _batch_reader(read_example, normalization_mean, normalization_std):
    def collate(rows):
        examples = [read_example(row) for row in rows]
        x = pad_sequence([torch.from_numpy((features - normalization_mean) / normalization_std)
                          for features, _, _ in examples], batch_first=True)
        y = pad_sequence([torch.from_numpy(y) for _, y, _ in examples], batch_first=True)
        valid = pad_sequence([torch.from_numpy(v) for _, _, v in examples], batch_first=True)
        lengths = torch.tensor([len(y) for _, y, _ in examples])
        mask = torch.arange(y.shape[1])[None, :] < lengths[:, None]
        return x, y, mask, valid
    return collate


def _epoch_loss(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, frames = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y, mask, valid in loader:
            if optimizer is not None:
                optimizer.zero_grad()
            logits = model(x, mask)
            loss = F.binary_cross_entropy_with_logits(logits[valid], y[valid])
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError('Получена неконечная ошибка обучения или настройки.')
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            n = int(valid.sum())
            total += value * n
            frames += n
    return total / frames


def _run_fold(split, folder, data_dir, model_class, dims, read_example, fit_normalization, settings):
    outer, inner = split['evaluation_fold'], split['calibration_fold']
    scale_mean, scale_std = fit_normalization(split['fit_rows'])
    collate = _batch_reader(read_example, scale_mean, scale_std)
    rng = torch.Generator().manual_seed(settings['seed'])
    batch_size = settings['batch_size']
    fit = DataLoader(split['fit_rows'], batch_size=batch_size, shuffle=True, collate_fn=collate, generator=rng)
    calibration = DataLoader(split['calibration_rows'], batch_size=batch_size, collate_fn=collate)
    torch.manual_seed(settings['seed'])
    model = model_class(dims, settings['channels'], settings['dilations'], settings['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    best_loss, best_epoch, best_weights = math.inf, 0, {}
    history = []
    for epoch in range(1, settings['epochs'] + 1):
        train_loss = _epoch_loss(model, fit, optimizer)
        calibration_loss = _epoch_loss(model, calibration)
        history.append(dict(epoch=epoch, train_loss=train_loss, calibration_loss=calibration_loss))
        if calibration_loss < best_loss:
            best_loss, best_epoch = calibration_loss, epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        print(f'  Эпоха {epoch}/{settings["epochs"]}: обучение {train_loss:.4f}, подбор эпохи {calibration_loss:.4f}', flush=True)

    # The shared evaluator reads validation_fold as the fold for scoring the saved weights.
    fold_settings = dict(settings, validation_fold=outer, calibration_fold=inner)
    evaluation_speakers = sorted({row['speaker_id'] for row in split['evaluation_rows']})
    data: dict[str, Any] = dict(
        fit_folds=split['fit_folds'], fit_examples=len(split['fit_rows']), calibration_fold=inner,
        calibration_examples=len(split['calibration_rows']), evaluation_fold=outer,
        evaluation_examples=len(split['evaluation_rows']), evaluation_speakers=evaluation_speakers, test_used=False,
    )
    folder.mkdir(exist_ok=False)
    torch.save(dict(model_state=best_weights, settings=fold_settings, feature_dims=dims,
                    best_epoch=best_epoch, best_calibration_loss=best_loss,
                    mean=torch.from_numpy(scale_mean), std=torch.from_numpy(scale_std)), folder / 'model.pt')
    _write_json(folder / 'metrics.json', dict(settings=fold_settings, data=data, history=history,
                                               best_epoch=best_epoch, best_calibration_loss=best_loss))
    lines = [f'# FrameTCN: фолд оценки {outer}', '',
             f"- Обучение: фолды {split['fit_folds']}, {data['fit_examples']} примеров.",
             f"- Выбор эпохи: фолд {inner}, {data['calibration_examples']} примеров.",
             f"- Внешняя оценка: фолд {outer}, дикторы {', '.join(evaluation_speakers)}, {data['evaluation_examples']} примеров.",
             '- Отдельный test не использован; внешний фолд не использован для подбора эпохи или порога.',
             f'- Лучшая эпоха: {best_epoch} (ошибка на фолде настройки: {best_loss:.4f}).', '',
             '| Эпоха | Ошибка обучения | Ошибка на фолде настройки |', '|---:|---:|---:|']
    lines.extend(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['calibration_loss']:.4f} |" for h in history)
    (folder / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # Only now score the outer fold, with the pre-set threshold and selected weights.
    localization = localization_metrics.update_validation_report(folder, data_dir, model_class)
    return dict(data, best_epoch=best_epoch, best_calibration_loss=best_loss, report=f'{folder.name}/report.md',
                frame=localization['frame'], durations=localization['durations'])


def _save_summary(folder, settings, results, expected):
    statistics = {}
    for key in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1'):
        values = [f['frame'][key] for f in results if f['frame'][key] is not None]
        statistics[key] = dict(mean=mean(values) if values else None,
                               std=stdev(values) if len(values) > 1 else None, folds=len(values))
    matrix = {key: sum(f['frame']['matrix'][key] for f in results) for key in ('tp', 'tn', 'fp', 'fn')}
    duration_totals = []
    for i, row in enumerate(results[0]['durations']):
        totals = {key: sum(f['durations'][i][key] for f in results)
                  for key in ('found', 'truth_total', 'false_alarm_records', 'negative_records')}
        duration_totals.append(dict(minimum_ms=row['minimum_ms'], **totals))
    _write_json(folder / 'metrics.json', dict(settings=settings, completed_folds=len(results), expected_folds=expected,
                                               test_used=False, folds=results, frame_summary=statistics,
                                               total_frame_matrix=matrix, duration_totals=duration_totals))

    def fmt(value):
        return '—' if value is None else f'{value:.3f}'

    lines = ['# Кросс-валидация FrameTCN', '', f'Завершено: {len(results)} из {expected} фолдов.',
             'Используется только train. В каждом прогоне своя новая модель. Порог фиксирован заранее.', '',
             '| Обучение | Выбор эпохи | Оценка | Диктор оценки | Лучшая эпоха | F1 | Найдено вставок | Ложные тревоги |',
             '|---|---:|---|---|---:|---:|---:|---:|']
    for f in results:
        d = f['durations'][0]
        lines.append(f"| {', '.join(map(str, f['fit_folds']))} | {f['calibration_fold']} | "
                     f"[{f['evaluation_fold']}]({f['report']}) | {', '.join(f['evaluation_speakers'])} | {f['best_epoch']} | "
                     f"{fmt(f['frame']['f1'])} | {d['found']} из {d['truth_total']} | "
                     f"{d['false_alarm_records']} из {d['negative_records']} |")
    lines += ['', 'В таблице по фолдам — результаты без фильтра длительности.', '',
              '## Среднее и разброс по фолдам', '', '| Метрика | Среднее | Стандартное отклонение |', '|---|---:|---:|']
    lines.extend(f"| {key} | {fmt(row['mean'])} | {fmt(row['std'])} |" for key, row in statistics.items())
    lines += ['', 'Матрица по всем кадрам: ' + ', '.join(f'{key.upper()} = {value}' for key, value in matrix.items()) + '.',
              '', '## Фильтр коротких отметок', '', '| Длительность | Найдено вставок (IoU ≥ 0,5) | Ложные тревоги |', '|---|---:|---:|']
    lines.extend(f"| {d['minimum_ms']} мс | {d['found']} из {d['truth_total']} | "
                 f"{d['false_alarm_records']} из {d['negative_records']} |" for d in duration_totals)
    lines += ['', 'Фильтры сравниваются для анализа. Отдельный test не использовался; финальная модель на всём train здесь не обучается.']
    (folder / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_cross_validation(rows, data_dir, results_dir, model_class, dims, read_example, fit_normalization, settings):
    if settings['epochs'] < 1 or settings['batch_size'] < 1:
        raise ValueError('Число эпох и размер порции должны быть положительными.')
    plan = plan_folds(rows)
    folder = results_dir / datetime.now().strftime('cv_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    print(f'Результаты кросс-валидации: {folder}', flush=True)
    torch.set_num_threads(settings['cpu_threads'])
    results = []
    for split in plan:
        outer, inner = split['evaluation_fold'], split['calibration_fold']
        print(f"Обучение {split['fit_folds']}; выбор эпохи {inner}; оценка {outer}", flush=True)
        results.append(_run_fold(split, folder / f'fold_{outer}', data_dir, model_class, dims,
                                 read_example, fit_normalization, settings))
        _save_summary(folder, settings, results, len(plan))
    return folder
