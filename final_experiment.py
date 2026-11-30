"""Full-train refit and a pre-specified filter comparison on the separate test split."""

import json
from datetime import datetime
from pathlib import Path
from statistics import median

import torch
from torch.utils.data import DataLoader

from cross_validation import _batch_reader, _epoch_loss
from localization_metrics import calculate_localization_metrics, predict_rows, save_localization_report


def run_final_experiment(cv_metrics, data_dir, results_dir, model_class, dims, feature_groups,
                         read_example, fit_normalization):
    cv_metrics = Path(cv_metrics)
    cv = json.loads(cv_metrics.read_text(encoding='utf-8'))
    folds = cv['folds']
    if not folds or not (cv['completed_folds'] == cv['expected_folds'] == len(folds)) or cv['test_used']:
        raise ValueError('Нужна завершённая кросс-валидация, не использовавшая test.')
    if len({f['evaluation_fold'] for f in folds}) != len(folds):
        raise ValueError('Во внешней оценке фолды должны встречаться по одному разу.')
    if list(feature_groups) != cv['settings']['feature_groups']:
        raise ValueError('Порядок групп признаков должен совпадать с выбранным CV-прогоном.')
    settings = dict(cv['settings'], epochs=int(median(f['best_epoch'] for f in folds) + .5),
                    threshold=0.5, minimum_durations_ms=[0, 200])

    data_dir = Path(data_dir)
    with (data_dir / 'manifest.jsonl').open(encoding='utf-8-sig') as manifest:
        rows = [json.loads(line) for line in manifest if line.strip()]
    train = [row for row in rows if row['split'] == 'train']
    test = [row for row in rows if row['split'] == 'test']
    if not train or not test:
        raise ValueError('В манифесте нужны непустые train и test.')
    for key in ('sample_id', 'source_id', 'speaker_id'):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError(f'Train и test пересекаются по {key}.')

    folder = Path(results_dir) / datetime.now().strftime('final_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Обучаем с нуля: {len(train)} примеров train, {settings['epochs']} эпох.", flush=True)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(settings['cpu_threads'])
        mean, std = fit_normalization(train)
        collate = _batch_reader(read_example, mean, std)
        loader = DataLoader(train, batch_size=settings['batch_size'], shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(settings['seed']))
        torch.manual_seed(settings['seed'])
        model = model_class(dims, settings['channels'], settings['dilations'], settings['dropout'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                      weight_decay=settings['weight_decay'])
        history = []
        for epoch in range(1, settings['epochs'] + 1):
            loss = _epoch_loss(model, loader, optimizer)
            history.append(dict(epoch=epoch, train_loss=loss, updates=len(loader)))
            print(f"Эпоха {epoch}/{settings['epochs']}: ошибка train {loss:.4f}", flush=True)

        # The epoch count was fixed before training: save the final weights, not a test-selected epoch.
        checkpoint = dict(model_state=model.state_dict(), settings=settings, feature_dims=tuple(dims),
                          trained_epochs=len(history), mean=torch.from_numpy(mean), std=torch.from_numpy(std))
        checkpoint_path = folder / 'model.pt'
        torch.save(checkpoint, checkpoint_path)
        data_summary = dict(fit_examples=len(train), test_examples=len(test),
                            fit_folds=sorted({r['fold'] for r in train}),
                            train_speakers=len({r['speaker_id'] for r in train}),
                            test_speakers=len({r['speaker_id'] for r in test}))
        metrics = dict(settings=settings, protocol='full_train_then_test', selected_cv=str(cv_metrics),
                       data=data_summary, history=history)
        (folder / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                             encoding='utf-8')
        report = ["# ЛР4: финальная FrameTCN", '',
                  f"- Обучение с нуля: {len(train)} примеров train, все фолды {data_summary['fit_folds']}.",
                  f"- Фиксированный бюджет: {len(history)} эпох — медиана по выбранному CV-прогону.",
                  f'- Источник настроек: `{cv_metrics.parent.name}`.',
                  f"- Отдельный test: {len(test)} примеров, {data_summary['test_speakers']} дикторов.",
                  '- Нормализация рассчитана только на train. Веса сохранены до тестовой оценки.',
                  '', '## Обучение', '', '| Эпоха | Ошибка на train | Обновлений весов |', '|---:|---:|---:|']
        report.extend(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['updates']} |" for h in history)
        (folder / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')

        # Score test once, then compare both predetermined filters on those same scores.
        print(f'Оцениваем сохранённую модель на {len(test)} примерах test…', flush=True)
        saved_checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        predictions = predict_rows(test, data_dir, model_class, saved_checkpoint)
        result = calculate_localization_metrics(predictions, settings['threshold'], settings['minimum_durations_ms'])
        raw, filtered = result['durations']
        comparison = dict(false_alarm_change=filtered['false_alarm_records'] - raw['false_alarm_records'],
                          found_change=filtered['found'] - raw['found'])
        result.update(split='test', examples=len(predictions), comparison=comparison)
        save_localization_report(folder, result, heading='## Тестовая оценка',
                                 intro='Одна и та же модель и те же оценки test: сравнение без фильтра и с фильтром 200 мс.')
        with (folder / 'report.md').open('a', encoding='utf-8') as report_file:
            report_file.write(f"\n### Сравнение\n\nФильтр 200 мс: изменение числа записей с ложной тревогой "
                              f"{comparison['false_alarm_change']:+d}, числа найденных вставок {comparison['found_change']:+d}.\n")
    finally:
        torch.set_num_threads(previous_threads)
    return folder
