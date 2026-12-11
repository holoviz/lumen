"""Helpers shared by the FlowDash node tests."""


def read_output(ops, name, port):
    """
    The output ``port`` of the node ``name``, in the form ``port`` names: a
    SQL node's ``data`` is its result as a DataFrame, ``value`` as a number.
    """
    editor = ops.editor
    instance_id = ops.instance_id(name)
    item = next(i for i in editor._tile_items if i["instance_id"] == instance_id)
    spec = editor.component_specs[item["component_id"]]
    value = getattr(editor.graph.get_state(instance_id), spec.resolve_name(port))
    return spec.read_output(port, value, editor.node_component(instance_id))
