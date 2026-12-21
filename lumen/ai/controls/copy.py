from __future__ import annotations

import weakref

import param

from panel.links import Callback
from panel.ui import IconButton, Row
from panel.viewable import Viewer


def _drop_callback(button_ref: weakref.ref, callback: Callback):
    # Runs as a finalizer, at any allocation on any thread, so it only reads a
    # weakref and the registry dict. Callback.unwatch() is avoided because
    # Panel guards it with a non-reentrant lock the collecting thread may hold.
    if (button := button_ref()) is None:
        return
    links = Callback.registry.get(button)
    if links and any(link is callback for link in links):
        Callback.registry[button] = [link for link in links if link is not callback]


class CopyControls(Viewer):
    """Controls for copying spec to clipboard."""

    interface = param.Parameter()

    layout_kwargs = param.Dict(default={})

    task = param.Parameter()

    view = param.Parameter(doc="The View to copy")

    def __init__(self, **params):
        super().__init__(**params)
        editor = getattr(self.view, "_editor", None)
        if editor is None:
            # Some editors (e.g. AnalysisOutput, DocumentEditor) don't render a
            # CodeEditor, so there's nothing to copy and we show no icon.
            self._row = Row(**self.layout_kwargs)
            return
        # Dynamically set description based on the language of the view
        language = getattr(self.view, 'language', 'yaml').upper()
        copy_icon = IconButton(
            icon="content_copy",
            active_icon="check",
            margin=(5, 0),
            toggle_duration=1000,
            description=f"Copy {language} to clipboard",
            size="small",
            color="primary",
            icon_size="0.9em",
        )
        # Panel keeps callbacks in a WeakKeyDictionary keyed by the button, and
        # the editor links back to the button through the view, so a strong
        # reference here would keep the button, view and its data alive forever.
        # A button that outlives its editor drops the callback, since rendering
        # it would dereference the dead proxy.
        callback = copy_icon.js_on_click(
            args={"code_editor": weakref.proxy(editor)},
            code="navigator.clipboard.writeText(code_editor.code);",
        )
        if isinstance(callback, Callback):
            weakref.finalize(editor, _drop_callback, weakref.ref(copy_icon), callback)
        self._row = Row(copy_icon, **self.layout_kwargs)

    def __panel__(self):
        return self._row
