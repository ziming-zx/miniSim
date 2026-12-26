"""Desktop array bridge. Only a running WebView2 session enables shared buffers."""
import base64
import ctypes
import json
import logging
import os
import uuid
import zlib

import numpy as np

_window = None


def connect(window):
    global _window
    if os.name == "nt" and not os.getenv("MINISIM_NO_SHARED"):
        _window = window


def _share(window, array):
    from System import Action
    from Microsoft.Web.WebView2.Core import CoreWebView2SharedBufferAccess

    ticket = uuid.uuid4().hex
    native = window.native

    def send():
        view = native.webview.CoreWebView2
        buffer = view.Environment.CreateSharedBuffer(array.nbytes)
        try:
            address = buffer.Buffer.ToInt64()
            if not address or buffer.Size != array.nbytes:
                raise RuntimeError("Invalid WebView2 buffer")
            ctypes.memmove(address, array.ctypes.data, array.nbytes)
            view.PostSharedBufferToScript(buffer, CoreWebView2SharedBufferAccess.ReadOnly,
                                          json.dumps(ticket))
        finally:
            buffer.Close()

    native.Invoke(Action(send))
    return ticket


def encode(array, dtype="<f4"):
    global _window
    values = np.ascontiguousarray(array, dtype=dtype)
    if _window is not None and values.nbytes >= 65536:
        try:
            return {"type": dtype, "shared": _share(_window, values)}
        except Exception:
            logging.getLogger(__name__).warning("Using compressed display transport", exc_info=True)
            _window = None
    raw = zlib.compress(memoryview(values).cast("B") if values.size else b"", 1)
    return {"type": dtype, "deflate": base64.b64encode(raw).decode("ascii")}
