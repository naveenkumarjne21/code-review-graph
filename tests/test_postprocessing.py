"""Tests for the shared post-processing pipeline."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from code_review_graph.graph import GraphStore
from code_review_graph.parser import EdgeInfo, NodeInfo
from code_review_graph.postprocessing import run_post_processing


@pytest.fixture
def store_with_data():
    """Create a store with seed data for post-processing tests."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    store = GraphStore(db_path)

    store.upsert_node(NodeInfo(
        kind="Function", name="handle", file_path="/repo/app.py",
        line_start=10, line_end=20, language="python",
        parent_name="Service", params="request", return_type="Response",
    ))
    store.upsert_node(NodeInfo(
        kind="Class", name="Service", file_path="/repo/app.py",
        line_start=5, line_end=40, language="python",
    ))
    store.upsert_node(NodeInfo(
        kind="Test", name="test_handle", file_path="/repo/test_app.py",
        line_start=1, line_end=10, language="python", is_test=True,
    ))
    store.upsert_edge(EdgeInfo(
        kind="CALLS", source="/repo/app.py::Service.handle",
        target="/repo/app.py::process", file_path="/repo/app.py", line=15,
    ))
    store.commit()
    yield store
    store.close()
    Path(db_path).unlink(missing_ok=True)


@pytest.fixture
def empty_store():
    """Create an empty store."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    store = GraphStore(db_path)
    yield store
    store.close()
    Path(db_path).unlink(missing_ok=True)


class TestRunPostProcessing:
    def test_returns_dict_with_expected_keys(self, store_with_data):
        result = run_post_processing(store_with_data)
        assert "signatures_computed" in result
        assert isinstance(result["signatures_computed"], int)

    def test_computes_signatures(self, store_with_data):
        result = run_post_processing(store_with_data)
        assert result["signatures_computed"] > 0

    def test_idempotent(self, store_with_data):
        run_post_processing(store_with_data)
        second = run_post_processing(store_with_data)
        assert second["signatures_computed"] == 0

    def test_empty_store_no_crash(self, empty_store):
        result = run_post_processing(empty_store)
        assert result["signatures_computed"] == 0

    def test_no_warnings_on_healthy_store(self, store_with_data):
        result = run_post_processing(store_with_data)
        assert "warnings" not in result


class TestStepIsolation:
    def test_fts_failure_does_not_block_flows(self, store_with_data):
        with patch(
            "code_review_graph.search.rebuild_fts_index",
            side_effect=ImportError("fts boom"),
        ):
            result = run_post_processing(store_with_data)
        assert result["signatures_computed"] > 0
        assert "flows_detected" in result
        assert "communities_detected" in result
        assert "warnings" in result

    def test_fts_import_failure_produces_warning(self, store_with_data):
        with patch(
            "code_review_graph.search.rebuild_fts_index",
            side_effect=ImportError("no search module"),
        ):
            result = run_post_processing(store_with_data)
        assert "warnings" in result
        assert any("FTS" in w for w in result["warnings"])

    def test_flow_import_failure_produces_warning(self, store_with_data):
        with patch(
            "code_review_graph.flows.trace_flows",
            side_effect=ImportError("no flows module"),
        ):
            result = run_post_processing(store_with_data)
        assert "warnings" in result
        assert any("Flow" in w for w in result["warnings"])

    def test_community_import_failure_still_has_signatures(self, store_with_data):
        with patch(
            "code_review_graph.communities.detect_communities",
            side_effect=ImportError("no communities"),
        ):
            result = run_post_processing(store_with_data)
        assert result["signatures_computed"] > 0
        assert "warnings" in result
        assert any("Community" in w for w in result["warnings"])
