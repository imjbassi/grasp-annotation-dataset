"""Tests for the exporter's streaming/fallback logic in ``_stream_export``.

Fake SDK objects model the documented Labelbox 6.x shape. The important
regressions: ``get_buffered_stream()`` must be called once, only a missing or
empty stream may fall back to ``task.result``, and an error while iterating the
stream must propagate instead of being swallowed.
"""

import pytest

from grasp_annot.export_coco import _stream_export


class _Out:
    def __init__(self, payload):
        self.json = payload


class _Task:
    def __init__(self, stream=None, stream_error=None, result=None, errors=None):
        self._stream = stream
        self._stream_error = stream_error
        self.result = result
        self.errors = errors
        self.stream_calls = 0
        self.waited = False

    def wait_till_done(self):
        self.waited = True

    def get_buffered_stream(self):
        self.stream_calls += 1
        if self._stream_error is not None:
            raise self._stream_error
        return iter(self._stream or [])


class _Project:
    def __init__(self, task=None, task_v2=None):
        self._task = task
        self._task_v2 = task_v2
        self.export_calls = 0
        self.export_v2_calls = 0

    def export(self, params=None):
        self.export_calls += 1
        return self._task

    def export_v2(self, params=None):
        self.export_v2_calls += 1
        return self._task_v2


class _TaskNoStream:
    def __init__(self, result=None, errors=None):
        self.result = result
        self.errors = errors
        self.waited = False

    def wait_till_done(self):
        self.waited = True


class _ProjectV2:
    """Older SDK shape: no ``export`` attribute at all, only ``export_v2``."""

    def __init__(self, task):
        self._task = task
        self.export_v2_calls = 0

    def export_v2(self, params=None):
        self.export_v2_calls += 1
        return self._task


def test_stream_is_called_once_and_used_in_preference_to_result():
    task = _Task(stream=[_Out({"id": 1}), _Out({"id": 2})], result=[{"id": 99}])
    project = _Project(task=task)
    records = list(_stream_export(project))
    assert records == [{"id": 1}, {"id": 2}]
    assert task.stream_calls == 1
    assert task.waited and project.export_calls == 1
    assert project.export_v2_calls == 0


def test_empty_stream_falls_back_to_task_result():
    task = _Task(stream=[], result=[{"id": 3}])
    assert list(_stream_export(_Project(task=task))) == [{"id": 3}]
    assert task.stream_calls == 1


def test_missing_stream_method_falls_back_to_task_result():
    task = _TaskNoStream(result=[{"id": 4}])
    assert list(_stream_export(_Project(task=task))) == [{"id": 4}]
    assert task.waited


def test_stream_api_type_error_falls_back_to_task_result():
    task = _Task(stream_error=TypeError("signature differs"), result=[{"id": 5}])
    assert list(_stream_export(_Project(task=task))) == [{"id": 5}]
    assert task.stream_calls == 1


def test_error_during_stream_iteration_is_not_swallowed():
    def stream():
        yield _Out({"id": 1})
        raise RuntimeError("stream broke mid-way")

    task = _Task(stream=stream(), result=[{"id": 99}])
    with pytest.raises(RuntimeError, match="stream broke mid-way"):
        list(_stream_export(_Project(task=task)))


def test_plain_dict_items_in_the_stream_are_yielded():
    task = _Task(stream=[{"id": 7}])
    assert list(_stream_export(_Project(task=task))) == [{"id": 7}]


def test_export_v2_path_warns_about_errors(capsys):
    task = _TaskNoStream(result=[{"id": 8}], errors=["bad row"])
    project = _ProjectV2(task)
    records = list(_stream_export(project))
    assert records == [{"id": 8}]
    assert project.export_v2_calls == 1
    assert "bad row" in capsys.readouterr().err
