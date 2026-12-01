"""List the video capture devices in DirectShow order (= OpenCV CAP_DSHOW index).

Plain ctypes COM, no extra dependency.  Each device has its friendly name ("HD Pro
Webcam C920") and its device path, which identifies the physical camera even when
plugging/unplugging a USB camera shifts the indices.  Anywhere this fails (other OS,
COM error) ``list_cameras()`` falls back to probing indices with OpenCV.
"""
import ctypes
import sys
from ctypes import POINTER, byref, c_void_p
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class CameraInfo:
    index: int          # OpenCV CAP_DSHOW index
    name: str           # friendly name, e.g. "Integrated Camera"
    path: str = ""      # DirectShow device path ("" if unknown)

    @property
    def key(self) -> str:
        """Stable identifier of the physical device (for the saved-settings file)."""
        return self.path or f"index:{self.index}"


# --------------------------------------------------------------------- COM plumbing
class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


class _VARIANT(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                ("r3", ctypes.c_ushort), ("ptr", c_void_p), ("pad", c_void_p)]


_CLSID_SystemDeviceEnum = "{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"
_IID_ICreateDevEnum = "{29840822-5B84-11D0-BD3B-00A0C911CE86}"
_CLSID_VideoInputDeviceCategory = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"
_IID_IPropertyBag = "{55272A00-42CB-11CE-8135-00AA004BB851}"
_VT_BSTR = 8
_CLSCTX_INPROC_SERVER = 1
_COINIT_APARTMENTTHREADED = 2


def _guid(s: str) -> _GUID:
    g = _GUID()
    ctypes.oledll.ole32.CLSIDFromString(ctypes.c_wchar_p(s), byref(g))
    return g


def _vcall(obj, index, argtypes, *args):
    """Call method ``index`` of COM interface pointer ``obj``; returns the HRESULT."""
    vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p)))[0]
    fn = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, *argtypes)(vtbl[index])
    return fn(obj, *args)


def _release(obj) -> None:
    if obj:
        _vcall(obj, 2, ())  # IUnknown::Release


def _read_prop(bag, name: str) -> str:
    var = _VARIANT()
    hr = _vcall(bag, 3, (ctypes.c_wchar_p, POINTER(_VARIANT), c_void_p),  # IPropertyBag::Read
                name, byref(var), None)
    try:
        if hr == 0 and var.vt == _VT_BSTR and var.ptr:
            return ctypes.wstring_at(var.ptr)
        return ""
    finally:
        ctypes.windll.oleaut32.VariantClear(byref(var))


def _dshow_devices() -> Optional[List[CameraInfo]]:
    """Video input devices in DirectShow enumeration order, or None on failure."""
    if sys.platform != "win32":
        return None
    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    dev_enum, enum_mon = c_void_p(), c_void_p()
    try:
        hr = ole32.CoCreateInstance(byref(_guid(_CLSID_SystemDeviceEnum)), None,
                                    _CLSCTX_INPROC_SERVER, byref(_guid(_IID_ICreateDevEnum)),
                                    byref(dev_enum))
        if hr != 0:
            return None
        hr = _vcall(dev_enum, 3, (POINTER(_GUID), POINTER(c_void_p), ctypes.c_ulong),
                    byref(_guid(_CLSID_VideoInputDeviceCategory)), byref(enum_mon), 0)
        if hr != 0 or not enum_mon:  # S_FALSE (1): no video devices at all
            return [] if hr == 1 else None
        iid_bag = _guid(_IID_IPropertyBag)
        out = []
        while True:
            moniker, fetched = c_void_p(), ctypes.c_ulong()
            hr = _vcall(enum_mon, 3, (ctypes.c_ulong, POINTER(c_void_p),  # IEnumMoniker::Next
                                      POINTER(ctypes.c_ulong)),
                        1, byref(moniker), byref(fetched))
            if hr != 0 or fetched.value == 0:
                break
            bag = c_void_p()
            try:
                hr = _vcall(moniker, 9, (c_void_p, c_void_p, POINTER(_GUID),  # BindToStorage
                                         POINTER(c_void_p)),
                            None, None, byref(iid_bag), byref(bag))
                name = path = ""
                if hr == 0 and bag:
                    name = _read_prop(bag, "FriendlyName")
                    path = _read_prop(bag, "DevicePath")
                idx = len(out)
                out.append(CameraInfo(idx, name or f"camera {idx}", path))
            finally:
                _release(bag)
                _release(moniker)
        return out
    except Exception:
        return None
    finally:
        _release(enum_mon)
        _release(dev_enum)
        if hr_init >= 0:  # S_OK / S_FALSE must be balanced; RPC_E_CHANGED_MODE must not
            ole32.CoUninitialize()


def _probe_indices(max_index: int = 6) -> List[CameraInfo]:
    """Fallback without names: indices that OpenCV can open (opening changes no settings)."""
    import cv2
    out = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        try:
            if cap.isOpened():
                out.append(CameraInfo(i, f"camera {i}"))
        finally:
            cap.release()
    return out


def list_cameras() -> List[CameraInfo]:
    devs = _dshow_devices()
    return devs if devs is not None else _probe_indices()


def find_camera(spec: str, cams: List[CameraInfo]) -> Optional[CameraInfo]:
    """Camera by index ("1") or by a case-insensitive part of its name ("c920")."""
    spec = spec.strip()
    if spec.isdigit():
        return next((c for c in cams if c.index == int(spec)), None)
    low = spec.lower()
    return next((c for c in cams if low in c.name.lower()), None)
