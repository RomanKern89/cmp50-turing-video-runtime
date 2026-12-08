"""Dev-only loader of the RT3 nodes for the GPU gate.

rt3_gate.sh installs this file as <dev ComfyUI>/custom_nodes/cmp50_rt3_gate/__init__.py next to copies of rt3_core.py
and rt3_nodes.py, and removes the package when the gate ends. The prod tree is never touched; the registration line
for the real cmp50_turing/__init__.py is in tve/wp/RT3/REPORT.md.
"""
import logging

LOG = logging.getLogger("cmp50.rt3")
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
try:
    from .rt3_nodes import register as _rt3_register
    _rt3_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_rt3_gate: RT3 nodes not registered")
