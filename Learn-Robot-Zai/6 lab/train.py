"""Обучение сверточной сети и сортировка Tiny ImageNet."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tensorflow import keras
from tensorflow.keras import layers

from data import (
    MODEL_PATH, SIZE, ZIP_PATH, archive_index, dataset, input_zip,
    load_classes, read_labels, training_files, validate_counts,
)


def make_model(class_count):
    inputs = keras.Input((SIZE, SIZE, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    x = layers.RandomFlip("horizontal", seed=42)(x)
    x = layers.Conv2D(32, 5, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    for filters in (48, 80, 128):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.15)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="tiny_imagenet_cnn")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.002),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(name="top5")],
    )
    return model


def learning_rate(epoch, total_epochs):
    progress = epoch / max(1, total_epochs - 1)
    return 0.0002 + 0.0018 * (1 + math.cos(math.pi * progress)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", default=ZIP_PATH)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--results", default="Results")
    parser.add_argument("--skip-sort", action="store_true", help="Только обучение и оценка.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Число эпох и размер пакета должны быть положительными.")
    output = Path(args.model)
    if output.suffix != ".keras":
        parser.error("Путь к модели должен иметь расширение .keras.")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = input_zip(args.zip)
    if not source.is_file():
        parser.error(f"Архив не найден: {source}")

    if not args.skip_sort and Path(args.results).exists():
        parser.error(f"Папка {args.results} уже существует. Выберите новый путь --results.")

    keras.utils.set_random_seed(42)
    with TemporaryDirectory(prefix="tiny_imagenet_") as temporary, ZipFile(source) as z:
        root, images = archive_index(z)
        ids, _, val = read_labels(z, root)
        configured = [item["wnid"] for item in load_classes()]
        if set(ids) != set(configured) or len(ids) != len(configured):
            raise ValueError("Классы архива расходятся с classes.json.")
        indices = {wnid: i for i, wnid in enumerate(configured)}
        train_ids = [name.split("/")[1] for name in images["train"]]
        val_ids = [val[Path(name).name] for name in images["val"]]
        validate_counts(ids, train_ids, val_ids)
        print(f"Обучение: {len(train_ids)} изображений. Проверка: {len(val_ids)}.", flush=True)
        train_paths = training_files(z, root, images["train"], Path(temporary))
        val_paths = training_files(z, root, images["val"], Path(temporary))
        train_data = dataset(train_paths, [indices[key] for key in train_ids], args.batch_size, True)
        val_data = dataset(val_paths, [indices[key] for key in val_ids], args.batch_size)

        model = make_model(len(ids))
        history = model.fit(
            train_data, epochs=args.epochs, verbose=2, shuffle=False,
            callbacks=[
                keras.callbacks.ModelCheckpoint(output),
                keras.callbacks.LearningRateScheduler(lambda epoch: learning_rate(epoch, args.epochs)),
            ],
        )
        model.save(output)
        print(f"Сохранена модель {output}", flush=True)
        metrics = model.evaluate(val_data, return_dict=True, verbose=2)
        report = {"train_images": len(train_ids), "validation_images": len(val_ids),
                  "epochs": args.epochs, "validation": metrics, "history": history.history}
        output.with_suffix(".metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Точность на val: {metrics['accuracy']:.2%}, top-5: {metrics['top5']:.2%}")
    if not args.skip_sort:
        from predict import Classifier, sort_archive
        sort_archive(source, Path(args.results), Classifier(output), args.batch_size)


if __name__ == "__main__":
    main()
