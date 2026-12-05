"""Проверка сохранённой Keras-модели на файлах и сортировка Tiny ImageNet."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tensorflow as tf
from tensorflow import keras

from data import (
    MODEL_PATH, PEOPLE, SIZE, ZIP_PATH, archive_index, decode_image, input_zip,
    is_image, load_classes, read_labels,
)
from person import DETECTOR_BATCH, PERSON_THRESHOLD, PersonDetector


@dataclass(frozen=True)
class Prediction:
    wnid: str
    class_name: str
    class_score: float
    cnn_category: str
    category_score: float
    category: str
    person_score: float


class Classifier:
    def __init__(self, path):
        self.model = keras.models.load_model(path, compile=False)
        self.classes = load_classes()
        self.categories = sorted({item["category"] for item in self.classes})
        self.groups = {item["wnid"]: item["category"] for item in self.classes}
        self.category_map = np.array([
            [item["category"] == category for category in self.categories]
            for item in self.classes
        ], dtype=np.float32)
        if self.model.output_shape[-1] != len(self.classes):
            raise ValueError("Число выходов модели расходится с classes.json.")
        self.person = None

    @tf.function(input_signature=[tf.TensorSpec([None], tf.string)])
    def predict_cnn(self, contents):
        images = tf.map_fn(
            decode_image, contents,
            fn_output_signature=tf.TensorSpec((SIZE, SIZE, 3), tf.float32),
        )
        return self.model(images, training=False)

    def category_predictions(self, scores):
        return scores @ self.category_map

    def predict(self, images, person_scores=None):
        scores = self.predict_cnn(tf.constant(images)).numpy()
        categories = self.category_predictions(scores)
        if person_scores is None:
            if self.person is None:
                self.person = PersonDetector()
            person_scores = np.concatenate([
                self.person.scores(images[i:i + DETECTOR_BATCH])
                for i in range(0, len(images), DETECTOR_BATCH)
            ])
        results = []
        for i, index in enumerate(scores.argmax(axis=1)):
            item = self.classes[index]
            best_category = int(categories[i].argmax())
            cnn_category = self.categories[best_category]
            person_score = float(person_scores[i])
            results.append(Prediction(
                item["wnid"], item["name"], float(scores[i, index]),
                cnn_category, float(categories[i, best_category]),
                PEOPLE if person_score >= PERSON_THRESHOLD else cnn_category,
                person_score,
            ))
        return results


def evaluate(archive_path, classifier, batch_size):
    """Проверка по официальной разметке val."""
    by_wnid = {item["wnid"]: i for i, item in enumerate(classifier.classes)}
    correct_class = correct_top5 = correct_category = total = 0
    with ZipFile(archive_path) as archive:
        root, images = archive_index(archive)
        _, _, val_labels = read_labels(archive, root)
        members = images["val"]
        for start in range(0, len(members), batch_size):
            names = members[start:start + batch_size]
            data = [archive.read(root + name) for name in names]
            scores = classifier.predict_cnn(tf.constant(data)).numpy()
            category_scores = classifier.category_predictions(scores)
            expected = [val_labels[PurePosixPath(name).name] for name in names]
            indices = np.array([by_wnid[wnid] for wnid in expected])
            correct_class += np.sum(scores.argmax(axis=1) == indices)
            best5 = np.argsort(scores, axis=1)[:, -5:]
            correct_top5 += np.sum(np.any(best5 == indices[:, None], axis=1))
            predictions = [classifier.categories[i] for i in category_scores.argmax(axis=1)]
            correct_category += sum(
                predicted == classifier.groups[wnid]
                for predicted, wnid in zip(predictions, expected)
            )
            total += len(names)
    metrics = {
        "validation_images": total,
        "accuracy_top1": float(correct_class / total),
        "accuracy_top5": float(correct_top5 / total),
        "category_accuracy": float(correct_category / total),
    }
    print(f"Проверка на {total:,} изображений val: "
          f"top-1 {metrics['accuracy_top1']:.2%}, top-5 {metrics['accuracy_top5']:.2%}, "
          f"категории {metrics['category_accuracy']:.2%}.", flush=True)
    return metrics


def sort_archive(archive_path, destination, classifier, batch_size, person_scores=None):
    """Копирует исходные байты снимков в Results и записывает предсказания."""
    if destination.exists():
        raise FileExistsError(f"Папка {destination} уже существует. Выберите новый путь --results.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sorting_", dir=destination.parent) as temp, ZipFile(archive_path) as archive:
        root, parts = archive_index(archive)
        names = [name for members in parts.values() for name in members]
        if person_scores is not None and len(person_scores) != len(names):
            raise ValueError("Число оценок детектора расходится с числом изображений.")
        stage = Path(temp) / "Results"
        stage.mkdir()
        counts = {
            category: Counter(dict.fromkeys(parts, 0))
            for category in sorted([*classifier.categories, PEOPLE])
        }
        for category in counts:
            (stage / category).mkdir()
        with (stage / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow([
                "source", "result", "cnn_wnid", "cnn_class", "cnn_class_score",
                "cnn_category", "cnn_category_score", "person_score",
            ])
            for start in range(0, len(names), batch_size):
                subset = names[start:start + batch_size]
                data = [archive.read(root + name) for name in subset]
                batch_scores = None if person_scores is None else person_scores[start:start + len(subset)]
                predictions = classifier.predict(data, batch_scores)
                for name, contents, prediction in zip(subset, data, predictions):
                    relative = PurePosixPath(name)
                    if ".." in relative.parts or "\\" in name:
                        raise ValueError(f"Недопустимый путь в архиве: {name}")
                    target = stage / prediction.category / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(contents)
                    counts[prediction.category][relative.parts[0]] += 1
                    writer.writerow([
                        name, target.relative_to(stage).as_posix(), prediction.wnid,
                        prediction.class_name, f"{prediction.class_score:.6f}",
                        prediction.cnn_category, f"{prediction.category_score:.6f}",
                        f"{prediction.person_score:.6f}",
                    ])
                done = start + len(subset)
                if start // 10000 != done // 10000 or done == len(names):
                    print(f"Отсортировано {done:,} из {len(names):,}", flush=True)
        summary = {
            "total": len(names), "person_threshold": PERSON_THRESHOLD,
            "splits": {key: len(members) for key, members in parts.items()},
            "categories": {key: {"total": sum(value.values()), **value} for key, value in counts.items()},
        }
        (stage / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        stage.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("input", nargs="?", type=Path, help="Путь к изображению или папке с изображениями.")
    mode.add_argument("--evaluate", action="store_true", help="Точность по разметке val.")
    mode.add_argument("--sort-archive", action="store_true", help="Сортировка всего Tiny ImageNet.")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--zip", default=ZIP_PATH)
    parser.add_argument("--results", type=Path, default=Path("Results"))
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size должен быть больше нуля.")
    if not Path(args.model).is_file():
        parser.error(f"Модель не найдена: {args.model}")
    source = input_zip(args.zip)
    if (args.evaluate or args.sort_archive) and not source.is_file():
        parser.error(f"Архив не найден: {source}")
    if args.sort_archive and args.results.exists():
        parser.error(f"Папка {args.results} уже существует. Выберите новый путь --results.")
    classifier = Classifier(args.model)
    if args.evaluate:
        evaluate(source, classifier, args.batch_size)
    elif args.sort_archive:
        sort_archive(source, args.results, classifier, args.batch_size)
    else:
        paths = []
        if args.input.is_file() and is_image(args.input.name):
            paths = [args.input]
        elif args.input.is_dir():
            paths = sorted(path for path in args.input.rglob("*") if path.is_file() and is_image(path.name))
        if not paths:
            parser.error(f"Изображения не найдены: {args.input}")
        for start in range(0, len(paths), args.batch_size):
            subset = paths[start:start + args.batch_size]
            for path, result in zip(subset, classifier.predict([path.read_bytes() for path in subset])):
                print(f"{path} → {result.category} | Tiny ImageNet: {result.class_name} "
                      f"({result.class_score:.1%}) | детектор человека: {result.person_score:.1%}")


if __name__ == "__main__":
    main()
