"""Offline tests for dataset/project reuse, global keys, and upload batching.

A fake Labelbox client models only what the pipeline calls, so these tests do
not need the SDK, an API key, or network access.
"""

import sys
import types
from pathlib import Path

import pytest

from grasp_annot import create_project as cp
from grasp_annot import upload_data as ud
from grasp_annot.config import Settings


def _settings():
    return Settings(
        api_key="test-key",
        project_name="proj",
        dataset_name="ds",
        ontology_name="onto",
        batch_name="batch",
    )


class _Task:
    def __init__(self):
        self.errors = []
        self.waited = False

    def wait_till_done(self):
        self.waited = True


class _Dataset:
    def __init__(self, name, uid):
        self.name = name
        self.uid = uid
        self.rows = None
        self.task = _Task()

    def create_data_rows(self, rows):
        self.rows = rows
        return self.task


class _Batch:
    def __init__(self, name, global_keys):
        self.name = name
        self.uid = "batch-1"
        self.global_keys = global_keys


class _Project:
    def __init__(self, name="proj", uid="proj-1"):
        self.name = name
        self.uid = uid
        self.batches = []
        self.connected = None

    def create_batch(self, name, global_keys, priority=5):
        batch = _Batch(name, list(global_keys))
        self.batches.append(batch)
        return batch

    def connect_ontology(self, ontology):
        self.connected = ontology


class _Ontology:
    def __init__(self, name="onto", uid="onto-1"):
        self.name = name
        self.uid = uid


class _Client:
    def __init__(self, projects=(), datasets=(), ontologies=()):
        self.projects = list(projects)
        self.datasets = list(datasets)
        self.ontologies = list(ontologies)
        self.created_datasets = []
        self.created_projects = []
        self.created_ontologies = []

    def get_projects(self, where=None):
        return list(self.projects)

    def get_datasets(self, where=None):
        return list(self.datasets)

    def get_ontologies(self, name_contains):
        return [o for o in self.ontologies if name_contains in o.name]

    def create_dataset(self, name):
        dataset = _Dataset(name, uid="new-dataset")
        self.created_datasets.append(dataset)
        self.datasets.append(dataset)
        return dataset

    def create_ontology(self, name, normalized, media_type):
        ontology = _Ontology(name, uid="new-ontology")
        self.created_ontologies.append(ontology)
        return ontology

    def create_project(self, name, media_type, description=None):
        project = _Project(name, uid="new-project")
        self.created_projects.append(project)
        return project


@pytest.fixture
def frames_dir(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "clip__f000001.jpg").write_bytes(b"one")
    sub = frames / "sub"
    sub.mkdir()
    (sub / "clip__f000002.jpg").write_bytes(b"two")
    monkeypatch.setattr(ud, "FRAMES_DIR", frames)
    return frames


def test_global_key_is_collision_free_and_keeps_root_names():
    root = Path("frames")
    assert ud._global_key(root / "demo_clip__f000009.png", root) == "demo_clip__f000009.png"
    a = ud._global_key(root / "a" / "b__c.jpg", root)
    b = ud._global_key(root / "a__b" / "c.jpg", root)
    assert a != b
    assert a == "a%2Fb__c.jpg"
    assert b == "a__b%2Fc.jpg"


def test_global_key_escapes_literal_percent():
    root = Path("frames")
    assert ud._global_key(root / "a%2Fb.jpg", root) == "a%252Fb.jpg"


def test_upload_reuses_existing_dataset_and_upserts_rows(frames_dir):
    dataset = _Dataset("ds", uid="existing-dataset")
    project = _Project()
    client = _Client(projects=[project], datasets=[dataset])

    result = ud.upload(_settings(), client=client)

    assert result == {
        "dataset_id": "existing-dataset",
        "batch_id": "batch-1",
        "count": 2,
        "reused_dataset": True,
    }
    assert client.created_datasets == []
    assert [r["global_key"] for r in dataset.rows] == [
        "clip__f000001.jpg",
        "sub%2Fclip__f000002.jpg",
    ]
    assert all(r["media_type"] == "IMAGE" for r in dataset.rows)
    assert dataset.task.waited
    assert len(project.batches) == 1
    assert project.batches[0].global_keys == [
        "clip__f000001.jpg",
        "sub%2Fclip__f000002.jpg",
    ]


def test_upload_creates_a_dataset_when_none_exists(frames_dir):
    project = _Project()
    client = _Client(projects=[project], datasets=[])

    result = ud.upload(_settings(), client=client)

    assert result["reused_dataset"] is False
    assert result["dataset_id"] == "new-dataset"
    assert [d.name for d in client.created_datasets] == ["ds"]
    assert len(client.created_datasets[0].rows) == 2


def test_upload_limit_caps_the_rows(frames_dir):
    project = _Project()
    dataset = _Dataset("ds", uid="existing-dataset")
    client = _Client(projects=[project], datasets=[dataset])

    result = ud.upload(_settings(), limit=1, client=client)

    assert result["count"] == 1
    assert [r["global_key"] for r in dataset.rows] == ["clip__f000001.jpg"]


def test_upload_requires_an_existing_project(frames_dir):
    client = _Client(projects=[], datasets=[])
    with pytest.raises(RuntimeError, match="not found"):
        ud.upload(_settings(), client=client)


def test_collect_frames_rejects_zero_limit(frames_dir):
    with pytest.raises(ValueError, match="positive"):
        ud._collect_frames(frames_dir, 0)


def test_create_project_reuses_existing_project_and_ontology():
    ontology = _Ontology()
    project = _Project()
    client = _Client(projects=[project], ontologies=[ontology])

    out = cp.create_project(_settings(), client=client)

    assert out == {"project_id": "proj-1", "ontology_id": "onto-1"}
    assert client.created_projects == [] and client.created_ontologies == []
    assert project.connected is None


def test_create_project_creates_when_missing(monkeypatch):
    client = _Client(projects=[], ontologies=[])
    fake_labelbox = types.SimpleNamespace(
        MediaType=types.SimpleNamespace(Image="IMAGE")
    )
    monkeypatch.setitem(sys.modules, "labelbox", fake_labelbox)
    monkeypatch.setattr(
        cp,
        "build_ontology",
        lambda: types.SimpleNamespace(asdict=lambda: {"tools": []}),
    )

    out = cp.create_project(_settings(), client=client)

    assert out == {"project_id": "new-project", "ontology_id": "new-ontology"}
    assert len(client.created_ontologies) == 1
    assert len(client.created_projects) == 1
    assert client.created_projects[0].connected is client.created_ontologies[0]
