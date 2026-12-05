"""Индекс Tiny ImageNet и общие параметры обработки изображений."""
from collections import Counter
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import tensorflow as tf

ZIP_PATH = "archive.zip"
MODEL_PATH = "tiny_imagenet_cnn.keras"
SIZE = 64
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
PEOPLE = "Люди"
CLASSES_PATH = Path(__file__).with_name("classes.json")


def load_classes():
    return json.loads(CLASSES_PATH.read_text(encoding="utf-8"))


def input_zip(path):
    path = Path(path)
    if path == Path(ZIP_PATH) and not path.is_file():
        fallback = Path("tiny-imagenet-200.zip")
        if fallback.is_file():
            return fallback
    return path


def is_image(name):
    return PurePosixPath(name).suffix.lower() in EXTENSIONS


def archive_index(z):
    """При наличии двух копий берём один полный набор, ближайший к корню."""
    names = {item.filename for item in z.infolist() if not item.is_dir()}
    candidates = sorted(
        (name.removesuffix("wnids.txt") for name in names
         if PurePosixPath(name).name == "wnids.txt"),
        key=lambda name: (len(PurePosixPath(name).parts), name),
    )
    for root in candidates:
        annotations = root + "val/val_annotations.txt"
        if annotations not in names or root + "words.txt" not in names:
            continue
        members = {part: [] for part in ("train", "val", "test")}
        for name in sorted(names):
            if name.startswith(root) and is_image(name):
                relative = name[len(root):]
                split = relative.split("/", 1)[0]
                if split in members:
                    members[split].append(relative)
        if all(members.values()):
            return root, members
    raise ValueError("В архиве нужна структура Tiny ImageNet: wnids.txt, words.txt, train, val, test.")


def read_labels(z, root):
    ids = z.read(root + "wnids.txt").decode().split()
    words = dict(line.split("\t", 1) for line in
                 z.read(root + "words.txt").decode().splitlines() if "\t" in line)
    val = {}
    for line in z.read(root + "val/val_annotations.txt").decode().splitlines():
        if line.strip():
            filename, wnid, *_ = line.split()
            val[filename] = wnid
    return ids, words, val


def training_files(z, root, images, destination):
    """Распаковывает только нужные изображения и возвращает пути в том же порядке."""
    paths = []
    for relative in images:
        parts = PurePosixPath(relative).parts
        if ".." in parts or "\\" in relative:
            raise ValueError(f"Недопустимый путь в архиве: {relative}")
        path = destination.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(z.read(root + relative))
        paths.append(str(path))
    return paths


def decode_image(contents):
    image = tf.io.decode_image(contents, channels=3, expand_animations=False)
    return tf.image.resize(image, (SIZE, SIZE), antialias=True)


def dataset(paths, labels, batch_size, shuffle=False):
    data = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        data = data.shuffle(len(paths), seed=42)
    data = data.map(
        lambda path, label: (decode_image(tf.io.read_file(path)), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def validate_counts(ids, training, validation):
    for labels, count in ((training, 500), (validation, 50)):
        if Counter(labels) != dict.fromkeys(ids, count):
            raise ValueError(f"Ожидалось по {count} размеченных изображений на каждый класс.")
