"""Read local LeRobot v3.0 and v2.x Parquet/image/video datasets without conversion."""

import io
import json
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .normalization import policy_stats, state_bounds
from .transforms import dynamics_state, eef, policy_vectors, select

ROLES = ("head", "left_wrist", "right_wrist")


def _parquet(path):
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ImportError(
            "LeRobot requires PyArrow. Install the train extra with pip install -e '.[train]'."
        ) from exc

    return pq.ParquetFile(path)


def _under(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative file, got {name}")
    return root / path


def _key(features, choices):
    choices = [choices] if isinstance(choices, str) else choices
    for key in choices:
        if key in features:
            return key
    raise KeyError(
        f"Cannot find {choices} in meta/info.json. Available features: {list(features)}"
    )


def _spec(features, value, default):
    if isinstance(value, str):
        value = {"key": value}
    value = dict(value or {})
    value["key"] = _key(features, value.get("key", default))
    return value


def _tasks(root):
    if (root / "meta/tasks.parquet").exists():
        rows = _parquet(root / "meta/tasks.parquet").read().to_pylist()
    elif (root / "meta/tasks.jsonl").exists():
        rows = [
            json.loads(line)
            for line in (root / "meta/tasks.jsonl").read_text().splitlines()
            if line.strip()
        ]
    else:
        return {}
    mapping = {}
    for i, row in enumerate(rows):
        label = row.get("task", row.get("__index_level_0__"))
        if label is None:
            # Named pandas indexes are stored under the index name.
            candidates = [v for v in row.values() if isinstance(v, str)]
            if len(candidates) != 1:
                raise ValueError("Ambiguous task metadata")
            label = candidates[0]
        mapping[int(row.get("task_index", i))] = str(label)
    return mapping


@dataclass
class Episode:
    number: int
    length: int
    path: Path
    start: int
    meta: dict


def _episodes(root, info, video_keys):
    template = info["data_path"]
    if info["codebase_version"].startswith("v2."):
        with (root / "meta/episodes.jsonl").open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                i = int(row["episode_index"])
                file = template.format(
                    episode_chunk=i // info["chunks_size"], episode_index=i
                )
                yield Episode(i, int(row["length"]), _under(root, file), 0, row)
        return
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        if video_keys:
            raise ValueError(
                "LeRobot v3 video datasets require meta/episodes for video time offsets"
            )
        # Some image-only conversions omit meta/episodes. Read one narrow column.
        for path in sorted((root / "data").rglob("*.parquet")):
            ids = (
                _parquet(path)
                .read(columns=["episode_index"])["episode_index"]
                .to_numpy()
            )
            if not len(ids):
                continue
            starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
            for a, b in zip(starts, starts[1:]):
                yield Episode(int(ids[a]), int(b - a), path, int(a), {})
        return
    origins = {}
    for path in files:
        pf = _parquet(path)
        keys = [
            key
            for key in pf.schema_arrow.names
            if key
            in (
                "episode_index",
                "length",
                "dataset_from_index",
                "dataset_to_index",
                "data/chunk_index",
                "data/file_index",
                "tasks",
            )
            or any(key.startswith(f"videos/{camera}/") for camera in video_keys)
        ]
        for row in pf.read(columns=keys).to_pylist():
            file = template.format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
            )
            begin = int(row["dataset_from_index"])
            length = int(row["length"])
            if int(row.get("dataset_to_index", begin + length)) != begin + length:
                raise ValueError("Inconsistent episode length")
            first = origins.setdefault(file, begin)
            if begin < first:
                raise ValueError("Unordered episode offsets in LeRobot metadata")
            yield Episode(
                int(row["episode_index"]),
                length,
                _under(root, file),
                begin - first,
                row,
            )


class Video:
    """Seek by stream PTS, then decode forward. Each worker owns its containers."""

    def __init__(self, path, fps):
        import av

        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_count = 1
        self.fps = fps
        self.frames = OrderedDict()

    def read(self, seconds):
        target = round(seconds * self.fps)
        if target in self.frames:
            return self.frames[target]
        last = next(reversed(self.frames), None)
        if last is None or not last < target <= last + 48:
            self.container.seek(
                max(0, int(seconds / self.stream.time_base)),
                stream=self.stream,
                backward=True,
            )
            self.iterator = self.container.decode(self.stream)
            self.frames.clear()
        for frame in self.iterator:
            if frame.pts is None:
                continue
            index = round(float(frame.pts * self.stream.time_base) * self.fps)
            if index > target:
                break
            if index >= target - 3:
                self.frames[index] = frame.to_ndarray(format="rgb24")
                if len(self.frames) > 16:
                    self.frames.popitem(last=False)
            if index == target:
                return self.frames[index]
        raise ValueError(f"No video frame at {seconds:.6f}s in {self.container.name}")


class LeRobotWindows(Dataset):
    def __init__(self, root, options, recipe):
        self.root = Path(root).expanduser().resolve()
        self.info = json.loads((self.root / "meta/info.json").read_text())
        version = self.info["codebase_version"]
        if version not in ("v2.0", "v2.1", "v3.0"):
            raise ValueError(f"Unsupported LeRobot version {version}")
        features = self.info["features"]
        self.fps = float(self.info["fps"])
        if self.fps <= 0:
            raise ValueError("Expected a positive LeRobot fps")
        self.options = options
        self.layout = recipe.get("benchmark")
        if self.layout and self.layout != "pi05" and options.get("policy_layout"):
            layout = options["policy_layout"]
            if layout not in ("robocasa", "robotwin", "libero") or self.layout not in (
                layout,
                "pretrain",
            ):
                raise ValueError("Custom policy layout and recipe do not match")
            self.layout = layout
        self.horizon = int(recipe["action_horizon"]) if self.layout else 0
        self.future = int(recipe.get("future_offset", 0))
        # All four pi0.5 controls use the same starts, without decoding targets
        # for a branch that does not need them.
        self.comparison_offset = (
            int(recipe.get("comparison_offset", 0)) if self.layout == "pi05" else 0
        )
        # A custom robot may share the 20D layout without using RoboTwin's
        # sampling protocol. Enable it only for the two downstream recipes.
        robotwin = recipe.get("benchmark") == "robotwin"
        self.right_padding = robotwin and options.get("right_padding", True)
        if not isinstance(self.right_padding, bool):
            raise ValueError("right_padding must be a boolean")
        # The benchmark recipe supplies the default. Already aligned datasets
        # can override it without shifting the observation or future scene.
        self.action_offset = (
            options.get("action_offset", recipe.get("action_offset", 0))
            if self.layout
            else 0
        )
        if type(self.action_offset) is not int or self.action_offset not in (0, 1):
            raise ValueError("action_offset must be 0 or 1")
        if self.layout and options.get("policy_layout") and self.layout != "pi05":
            self.horizon = int(options.get("action_horizon", self.horizon))
            if self.future:
                self.future = int(options.get("future_offset", self.future))
        if (
            (self.layout and self.horizon <= 0)
            or self.future < 0
            or (recipe.get("scene_weight") and self.future == 0)
        ):
            raise ValueError(
                "Action horizon and supervised future offset must be positive"
            )
        if recipe.get("stage") == "stage2":
            self.future = int(options.get("future_offset", 32))
            if not 1 <= self.future <= recipe["model"]["dynamics"]["max_horizon"]:
                raise ValueError("Invalid tokenizer future_offset")
        if self.layout == "pi05" and self.horizon <= 0:
            raise ValueError("Invalid pi0.5 action horizon")
        if self.layout:
            for key, actual in (
                ("action_horizon", self.horizon),
                ("future_offset", self.future),
            ):
                if actual and int(options.get(key, actual)) != actual:
                    raise ValueError(
                        f"Dataset {key} conflicts with the training recipe ({actual})"
                    )
        default = {
            "head": [
                "observation.images.head",
                "observation.image",
                "image",
                "observation.images.image",
                "observation.images.base_0_rgb",
            ],
            "left_wrist": [
                "observation.images.left_wrist",
                "left_wrist_image",
                "observation.images.left_wrist_0_rgb",
            ],
            "right_wrist": [
                "observation.images.right_wrist",
                "observation.images.right_wrist_0_rgb",
                "observation.images.wrist_image",
                "wrist_image",
                "right_wrist_image",
            ],
        }
        mapping = options.get("cameras")
        if mapping is None:
            mapping = {
                k: v for k, v in default.items() if set(v).intersection(features)
            }
        if not mapping or set(mapping).difference(ROLES):
            raise ValueError(
                "Map image columns to head, left_wrist or right_wrist in --dataset"
            )
        self.cameras = {
            role: _key(features, mapping[role]) for role in ROLES if role in mapping
        }
        if len(set(self.cameras.values())) != len(self.cameras):
            raise ValueError("Each camera must reference a distinct feature")
        self.video_keys = {
            key for key in self.cameras.values() if features[key]["dtype"] == "video"
        }
        self.columns = set(self.cameras.values()) - self.video_keys
        self.columns.add("episode_index")
        if self.video_keys:
            self.columns.add("timestamp")
        self.dynamics = bool(
            recipe.get("stage") == "stage2" and options.get("dynamics", False)
        )
        if self.layout or self.dynamics:
            self.state = _spec(
                features, options.get("state"), ["observation.state", "state"]
            )
            self.columns.add(self.state["key"])
        if self.dynamics:
            spec = self.state
            self.bounds = None
            if spec.get("representation") != "normalized_20d":
                if spec.get("representation") != "absolute_eef":
                    raise ValueError(
                        "Set state.representation to absolute_eef for dynamics, or disable dynamics"
                    )
                self.bounds = state_bounds(self.root, spec)
        if self.layout:
            self.action = _spec(features, options.get("action"), ["action", "actions"])
            if (
                robotwin
                and self.action_offset
                and any(
                    spec.get("representation") != "absolute_eef"
                    for spec in (self.state, self.action)
                )
            ):
                raise ValueError(
                    "action_offset=1 requires unshifted absolute_eef state and action"
                )
            self.columns.add(self.action["key"])
            self.language = options.get("language", {}).get("key", "task")
            self.tasks = _tasks(self.root)
            if self.language in features:
                self.columns.add(self.language)
            elif self.language == "task" and "task_index" in features:
                self.columns.add("task_index")
            elif self.language != "task":
                raise KeyError(self.language)
        self.episodes = []
        counts = []
        split = options.get("split", "train")
        interval = self.info.get("splits", {}).get(split)
        if not interval and split != "train":
            raise ValueError(f"Unknown split {split}")
        start, end = (
            map(int, interval.split(":"))
            if interval
            else (0, int(self.info["total_episodes"]))
        )
        chosen = set(options["episodes"]) if "episodes" in options else None
        seen = set()
        for ep in _episodes(self.root, self.info, self.video_keys):
            if ep.number in seen:
                raise ValueError(
                    f"Duplicate episode {ep.number} or episode split across data files"
                )
            seen.add(ep.number)
            if not start <= ep.number < end or (
                chosen is not None and ep.number not in chosen
            ):
                continue
            count = self.window_count(ep)
            if count > 0:
                self.episodes.append(ep)
                counts.append(count)
        if not counts:
            raise ValueError(
                "No full windows in the selected split. Check horizon, offset and episode lengths."
            )
        self.ends = np.cumsum(counts)
        self.tables = OrderedDict()
        self.videos = OrderedDict()

    def __len__(self):
        return int(self.ends[-1])

    def __getstate__(self):
        return {**vars(self), "tables": OrderedDict(), "videos": OrderedDict()}

    def _table(self, path, vectors_only=False):
        if path not in self.tables:
            if len(self.tables) >= 2:
                self.tables.popitem(last=False)
            columns = (
                {self.state["key"], self.action["key"]}
                if vectors_only
                else self.columns
            )
            table = _parquet(path).read(columns=sorted(columns), use_threads=False)
            if missing := columns.difference(table.column_names):
                raise KeyError(f"Missing columns {missing} in {path.name}")
            self.tables[path] = table
        self.tables.move_to_end(path)
        return self.tables[path]

    def _image(self, ep, table, index, key):
        if key not in self.video_keys:
            item = table[key][index].as_py()
            if isinstance(item, dict):
                item = item.get("bytes") or item.get("path")
            if isinstance(item, bytes):
                item = io.BytesIO(item)
            elif isinstance(item, str):
                item = _under(self.root, item)
            else:
                raise ValueError(f"Expected encoded image bytes or path in {key}")
            with Image.open(item) as im:
                return np.asarray(im.convert("RGB"))
        video = self.info["video_path"]
        timestamp = float(table["timestamp"][index].as_py())
        if self.info["codebase_version"] == "v3.0":
            field = f"videos/{key}/"
            file = video.format(
                video_key=key,
                chunk_index=ep.meta[field + "chunk_index"],
                file_index=ep.meta[field + "file_index"],
            )
            timestamp += float(ep.meta[field + "from_timestamp"])
            if (
                field + "to_timestamp" in ep.meta
                and timestamp >= ep.meta[field + "to_timestamp"]
            ):
                raise ValueError("Frame beyond video episode boundary")
        else:
            file = video.format(
                video_key=key,
                episode_chunk=ep.number // self.info["chunks_size"],
                episode_index=ep.number,
            )
        if file not in self.videos:
            if len(self.videos) >= 6:
                self.videos.popitem(last=False)[1].container.close()
            self.videos[file] = Video(_under(self.root, file), self.fps)
        self.videos.move_to_end(file)
        return self.videos[file].read(timestamp)

    def window_count(self, ep):
        # Only action targets can be padded. Always require real future RGB.
        margin = 0 if self.right_padding else self.action_offset + self.horizon - 1
        return max(0, ep.length - max(margin, self.future, self.comparison_offset))

    def _vectors(self, table, row, *, episode_end=None):
        state = table[self.state["key"]][row].as_py()
        start = row + self.action_offset
        count = self.horizon
        if self.right_padding:
            if episode_end is None or row >= episode_end:
                raise ValueError("RoboTwin padding requires a valid episode boundary")
            count = min(count, episode_end - start)
        if count == 0:
            # The original raw-pose reader fills an empty future with zeros
            # after rotation conversion and before subtracting the anchor.
            pose = eef(select(state, self.state), self.state)
            target = np.zeros_like(pose)
            target[..., :3] = -pose[..., :3]
            return pose.reshape(-1), np.repeat(
                target.reshape(1, -1), self.horizon, axis=0
            )
        actions = table[self.action["key"]].slice(start, count).to_pylist()
        if len(actions) != count:
            raise ValueError("Action data ends before the declared episode boundary")
        if count < self.horizon:
            actions.extend([actions[-1]] * (self.horizon - count))
        layout = self.layout
        if layout == "pi05":
            layout = self.options.get("policy_layout", "pi05")
        return policy_vectors(state, actions, self.state, self.action, layout)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = bisect_right(self.ends, index)
        ep = self.episodes[pos]
        row = ep.start + int(index) - (int(self.ends[pos - 1]) if pos else 0)
        table = self._table(ep.path)
        episode_end = ep.start + ep.length
        action_stop = row + self.action_offset + self.horizon - 1
        if self.right_padding:
            action_stop = min(action_stop, episode_end - 1)
        stop = max(action_stop, row + self.future)
        if (
            stop >= episode_end
            or stop >= len(table)
            or table["episode_index"][row].as_py() != ep.number
            or table["episode_index"][stop].as_py() != ep.number
        ):
            raise ValueError(
                f"Window would cross episode {ep.number}. Check data offsets."
            )

        def rgb(i):
            views = [self._image(ep, table, i, key) for key in self.cameras.values()]
            return np.stack(views) if len({im.shape for im in views}) == 1 else views

        sample = dict(rgb=rgb(row), cameras=list(self.cameras))
        if self.future:
            sample.update(future_rgb=rgb(row + self.future), horizon=self.future)
        if self.dynamics:
            for name, i in (
                ("robot_state", row),
                ("future_robot_state", row + self.future),
            ):
                sample[name], sample[name + "_mask"] = dynamics_state(
                    table[self.state["key"]][i].as_py(), self.state, self.bounds
                )
        if self.layout:
            sample["state"], sample["actions"] = self._vectors(
                table, row, episode_end=episode_end
            )
            width = {"libero": 7, "robocasa": 10, "robotwin": 20, "pretrain": 26}.get(
                self.layout
            )
            if width and (
                sample["state"].shape not in ((width,), (26,))
                or sample["actions"].shape
                not in ((self.horizon, width), (self.horizon, 26))
            ):
                raise ValueError(
                    f"Expected {self.layout} state/actions with width {width} or padded 26. Check --dataset field indices and pose convention."
                )
            if self.language in table.column_names and self.language != "task_index":
                task = table[self.language][row].as_py()
            elif "task_index" in table.column_names:
                task = self.tasks[int(table["task_index"][row].as_py())]
            elif len(ep.meta.get("tasks", [])) == 1:
                task = ep.meta["tasks"][0]
            else:
                raise ValueError("Missing per-frame task or task metadata")
            if task is None or not str(task).strip():
                raise ValueError("Empty task description")
            sample["instruction"] = str(task)
        return sample

    def apply_recipe(self, cfg):
        """Bind the camera layout to a new policy without changing a released model."""
        if self.layout and (self.action_offset or "action_offset" in cfg):
            cfg["action_offset"] = self.action_offset
        if self.layout and self.layout != "pi05":
            cfg["camera_roles"] = list(self.cameras)
            if self.options.get("policy_layout"):
                cfg.update(
                    policy_layout=self.layout,
                    action_horizon=self.horizon,
                    future_offset=self.future,
                    state_as_string=self.layout != "libero",
                    prompt_fps=self.fps,
                    robot_name=self.options.get("robot_name", "Robot"),
                )
            if self.options.get("policy_normalization"):
                cfg["policy_stats"] = policy_stats(
                    self, self.options["policy_normalization"]
                )
