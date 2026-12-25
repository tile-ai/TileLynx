"""Worker-local observation bindings managed by runtime.builds."""

_active = None
_buffers = None


def buffer_bindings():
    return dict(_buffers or {})
