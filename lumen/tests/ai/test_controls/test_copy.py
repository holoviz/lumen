"""Tests for copy controls."""
import gc
import sys
import weakref

from unittest.mock import MagicMock, Mock, patch

import pytest

from bokeh.document import Document
from bokeh.models import CustomJS
from panel.links import Callback
from panel.ui import Column
from panel.widgets import CodeEditor

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from lumen.ai.controls.copy import CopyControls, _drop_callback
from lumen.tests.threads import collect, referrer_chains


class MockView:
    """Mock view object for testing."""

    def __init__(self, spec="type: bar", language="yaml"):
        self.spec = spec
        self.language = language
        self._editor = MagicMock()
        self._editor.code = spec


class MockTask:
    """Mock task object for testing."""

    def __init__(self):
        self.actor = MagicMock()


class MockInterface:
    """Mock interface object for testing."""

    def __init__(self):
        self.messages = []


class TestCopyControls:
    """Tests for CopyControls class."""

    def test_initialization(self):
        """Test CopyControls initialization."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        assert controls.interface is interface
        assert controls.view is view
        assert controls.task is task
        assert controls.layout_kwargs == {}

    def test_initialization_with_layout_kwargs(self):
        """Test CopyControls initialization with custom layout kwargs."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()
        layout_kwargs = {"margin": (10, 5), "sizing_mode": "stretch_width"}

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task,
            layout_kwargs=layout_kwargs
        )

        assert controls.layout_kwargs == layout_kwargs

    def test_creates_icon_button(self):
        """Test that CopyControls creates an IconButton with correct properties."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        # Access the row to check its contents
        row = controls._row

        # The row should have one child (the icon button)
        assert len(row.objects) == 1
        icon_button = row.objects[0]

        # Verify icon button properties
        assert icon_button.icon == "content_copy"
        assert icon_button.active_icon == "check"
        assert icon_button.description == "Copy YAML to clipboard"  # Default language is yaml
        assert icon_button.size == "small"
        assert icon_button.color == "primary"
        assert icon_button.icon_size == "0.9em"
        assert icon_button.margin == (5, 0)
        assert icon_button.toggle_duration == 1000

    def test_javascript_click_handler(self):
        """Test that the copy button has JavaScript click handler configured."""
        interface = MockInterface()
        view = MockView(spec="type: bar\ndata: values")
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        icon_button = controls._row.objects[0]

        # Verify js_on_click was called by checking _models
        # The button should have JS callbacks registered
        assert hasattr(icon_button, '_models')

    def test_javascript_code_references_clipboard(self):
        """Test that JavaScript code uses navigator.clipboard.writeText."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        # Mock js_on_click to capture the code argument
        captured_code = []
        captured_args = []

        with patch('panel.ui.IconButton.js_on_click') as mock_js_on_click:
            def capture_js_call(args, code):
                captured_args.append(args)
                captured_code.append(code)

            mock_js_on_click.side_effect = capture_js_call

            controls = CopyControls(
                interface=interface,
                view=view,
                task=task
            )

            # Verify js_on_click was called
            assert mock_js_on_click.called

            # Verify the code includes clipboard API call
            assert len(captured_code) > 0
            js_code = captured_code[0]
            assert 'navigator.clipboard.writeText' in js_code
            assert 'code_editor.code' in js_code

            # Verify args includes code_editor
            assert len(captured_args) > 0
            assert 'code_editor' in captured_args[0]

    def test_panel_returns_row(self):
        """Test __panel__ returns the row component."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        panel = controls.__panel__()
        assert panel is controls._row

    def test_view_editor_reference(self):
        """Test that the view's editor is correctly referenced."""
        interface = MockInterface()
        spec_content = "type: line\nx: date\ny: value"
        view = MockView(spec=spec_content)
        task = MockTask()

        # Mock js_on_click to capture args
        captured_args = []

        with patch('panel.ui.IconButton.js_on_click') as mock_js_on_click:
            def capture_args(args, code):
                captured_args.append(args)

            mock_js_on_click.side_effect = capture_args

            controls = CopyControls(
                interface=interface,
                view=view,
                task=task
            )

            # Verify the editor reference matches the view's editor
            assert len(captured_args) > 0
            proxy = captured_args[0]['code_editor']
            assert any(ref is proxy for ref in weakref.getweakrefs(view._editor))

    def test_multiple_instances_independent(self):
        """Test that multiple CopyControls instances are independent."""
        interface = MockInterface()
        view1 = MockView(spec="spec1")
        view2 = MockView(spec="spec2")
        task1 = MockTask()
        task2 = MockTask()

        controls1 = CopyControls(interface=interface, view=view1, task=task1)
        controls2 = CopyControls(interface=interface, view=view2, task=task2)

        # Each should have their own row
        assert controls1._row is not controls2._row

        # Each should have their own button
        button1 = controls1._row.objects[0]
        button2 = controls2._row.objects[0]
        assert button1 is not button2

    def test_layout_kwargs_applied_to_row(self):
        """Test that layout_kwargs are applied to the Row component."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()
        layout_kwargs = {
            "margin": (20, 10),
            "sizing_mode": "fixed",
            "width": 200
        }

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task,
            layout_kwargs=layout_kwargs
        )

        # Verify layout kwargs were passed to Row
        row = controls._row
        assert row.margin == (20, 10)
        assert row.sizing_mode == "fixed"
        assert row.width == 200

    def test_view_without_editor(self):
        """A view without an editor renders no copy icon instead of erroring."""
        interface = MockInterface()
        view = Mock(spec=["spec", "language"])
        view.spec = "type: bar"
        view.language = "yaml"
        # Intentionally no editor attribute
        task = MockTask()

        # Should not raise; there is nothing to copy, so no icon is shown.
        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        assert len(controls._row.objects) == 0
        assert controls.__panel__() is controls._row

    def test_different_view_specs(self):
        """Test CopyControls with different spec content."""
        interface = MockInterface()
        task = MockTask()

        # Test with simple spec
        view1 = MockView(spec="type: bar")
        controls1 = CopyControls(interface=interface, view=view1, task=task)
        # Just verify it was created successfully
        assert controls1._row is not None

        # Test with complex spec
        complex_spec = """
type: line
x: date
y: value
color: category
title: Sales Over Time
"""
        view2 = MockView(spec=complex_spec)
        controls2 = CopyControls(interface=interface, view=view2, task=task)
        assert controls2._row is not None

    def test_button_toggle_behavior(self):
        """Test that button has toggle behavior configured."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        icon_button = controls._row.objects[0]

        # Verify toggle duration is set (visual feedback when clicked)
        assert icon_button.toggle_duration == 1000

        # Verify it changes icon when active (visual confirmation)
        assert icon_button.icon == "content_copy"
        assert icon_button.active_icon == "check"

    def test_description_tooltip(self):
        """Test that button has helpful description for tooltip."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        icon_button = controls._row.objects[0]

        # Verify description exists and is helpful
        assert icon_button.description == "Copy YAML to clipboard"  # Default language is yaml

    def test_description_tooltip_sql(self):
        """Test that button description changes for SQL language."""
        interface = MockInterface()
        view = MockView(language="sql")
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        icon_button = controls._row.objects[0]

        # Verify description reflects SQL language
        assert icon_button.description == "Copy SQL to clipboard"

    def test_button_styling(self):
        """Test that button has correct styling properties."""
        interface = MockInterface()
        view = MockView()
        task = MockTask()

        controls = CopyControls(
            interface=interface,
            view=view,
            task=task
        )

        icon_button = controls._row.objects[0]

        # Verify styling properties
        assert icon_button.size == "small"
        assert icon_button.color == "primary"
        assert icon_button.icon_size == "0.9em"
        assert icon_button.margin == (5, 0)


class EditorView:
    """A view that holds its controls, as LumenEditor does through its footer."""

    def __init__(self):
        self.language = "sql"
        self._editor = CodeEditor(value="SELECT 1")
        self.controls = CopyControls(view=self)


def test_copy_controls_do_not_keep_the_editor_alive():
    view = EditorView()
    button = view.controls._row.objects[0]
    assert button in Callback.registry
    editor_ref, button_ref = weakref.ref(view._editor), weakref.ref(button)
    del view, button
    report = {}
    freed = collect(until=lambda: editor_ref() is None and button_ref() is None, report=report)
    if not freed:
        editor, button = editor_ref(), button_ref()
        pytest.fail(
            f"editor alive: {editor is not None}, button alive: {button is not None}, "
            f"collect() report: {report}, referrers: {referrer_chains(editor, button)}"
        )


def test_copy_button_click_reads_the_rendered_editor():
    view = EditorView()
    layout = Column(view._editor, view.controls)
    root = layout.get_root(Document())
    editor_model = view._editor._models[root.ref['id']][0]
    button_model = view.controls._row.objects[0]._models[root.ref['id']][0]
    callbacks = [
        cb for cbs in button_model.js_event_callbacks.values() for cb in cbs
        if isinstance(cb, CustomJS)
    ]
    assert len(callbacks) == 1
    assert callbacks[0].args['code_editor'] is editor_model
    assert 'navigator.clipboard.writeText(code_editor.code)' in callbacks[0].code


def test_copy_button_that_outlives_its_editor_still_renders():
    view = EditorView()
    row = view.controls._row
    button = row.objects[0]
    editor_ref = weakref.ref(view._editor)
    del view
    # The editor's finalizer drops the callback, on whichever thread collected it
    assert collect(until=lambda: editor_ref() is None and not Callback.registry.get(button))
    root = Column(row).get_root(Document())
    button_model = button._models[root.ref['id']][0]
    assert not any(
        isinstance(cb, CustomJS) for cbs in button_model.js_event_callbacks.values() for cb in cbs
    )


class MockEditorView:
    language = "sql"

    def __init__(self):
        self._editor = MagicMock()
        self.controls = CopyControls(view=self)


def _mocked_js_on_click():
    # As the clipboard tests above do: js_on_click patched to return None
    with patch('panel.ui.IconButton.js_on_click', side_effect=lambda args, code: None):
        view = MockEditorView()
    return weakref.ref(view._editor), view, None


def _button_freed_first():
    view = EditorView()
    editor = view._editor
    button_ref = weakref.ref(view.controls._row.objects[0])
    view.controls = None
    assert collect(until=lambda: button_ref() is None)
    return weakref.ref(editor), editor, None


def _button_outlives_editor():
    view = EditorView()
    button = view.controls._row.objects[0]
    view.controls._row = None
    return weakref.ref(view._editor), view, button


@pytest.mark.parametrize("setup", [_mocked_js_on_click, _button_freed_first, _button_outlives_editor])
def test_editor_finalizer_never_raises(setup, monkeypatch):
    unraisable = []

    def hook(u):
        # Only record errors raised by our finalizer, and never keep the
        # traceback, whose frames would hold the editor alive.
        tb = u.exc_traceback
        while tb is not None:
            if tb.tb_frame.f_code is _drop_callback.__code__:
                unraisable.append(repr(u.exc_value))
                break
            tb = tb.tb_next

    gc.collect()
    monkeypatch.setattr(sys, "unraisablehook", hook)
    editor_ref, owner, button = setup()
    del owner
    assert collect(until=lambda: editor_ref() is None)
    assert unraisable == []
    if button is not None:
        assert not Callback.registry.get(button)
