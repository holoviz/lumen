import gc

import panel as pn

from panel.tests.util import serve_component

from lumen.tests.flowdash._helpers import stop_ui_servers


def test_a_session_left_running_at_teardown_ignores_later_busy_changes(page):
    serve_component(page, pn.ui.Page(main=[pn.ui.Button(label="Go")]))
    page.get_by_role("button", name="Go").wait_for()
    (_, _, doc, _), = pn.state._views.values()
    # What a callback still running at the end of a test does, so the server
    # does not destroy the session when it stops.
    doc.session_context.session.block_expiration()
    del doc

    stop_ui_servers()
    gc.collect()

    pn.state._set_busy(True)
    pn.state._set_busy(False)
