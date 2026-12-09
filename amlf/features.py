"""Static PE feature extraction (Representation layer).

Reproduces the ClaMP feature definitions (Kumar et al., ClaMP integrated
feature extraction script) for the 20 features used by the framework, so that
a file uploaded to the application is described exactly like the training
data.

The file is only *parsed* with ``pefile``; it is never executed or modified.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pefile

from . import config as C

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class InvalidSampleError(ValueError):
    """Raised when the input is not a parseable Windows PE file."""


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def _section_name(section) -> str:
    return section.Name.split(b"\x00")[0].decode("latin-1", errors="ignore")


def _has_version_info(pe) -> int:
    """1 if the version resource holds FileVersion, ProductVersion, ProductName
    and CompanyName and a VS_FIXEDFILEINFO block (ClaMP 'fileinfo')."""
    required = {b"FileVersion", b"ProductVersion", b"ProductName", b"CompanyName"}
    if not getattr(pe, "VS_FIXEDFILEINFO", None):
        return 0
    for group in getattr(pe, "FileInfo", []) or []:
        entries = group if isinstance(group, list) else [group]
        for fi in entries:
            for table in getattr(fi, "StringTable", []) or []:
                keys = set(getattr(table, "entries", {}).keys())
                if required.issubset(keys):
                    return 1
    return 0


def validate_sample(data: bytes) -> None:
    """Input validation (report Algorithm 1, step 3)."""
    if not data:
        raise InvalidSampleError("Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidSampleError("File exceeds the 50 MB limit.")
    if data[:2] != b"MZ":
        raise InvalidSampleError("Not a Windows PE file (missing 'MZ' DOS header).")


def extract_features(data: bytes) -> dict:
    """Return {'features': {name: value}, 'meta': {...}} for a PE file."""
    validate_sample(data)
    try:
        pe = pefile.PE(data=data, fast_load=False)
    except pefile.PEFormatError as exc:
        raise InvalidSampleError(f"Not a valid PE file: {exc}") from exc

    try:
        fh, oh = pe.FILE_HEADER, pe.OPTIONAL_HEADER
        names = [_section_name(s) for s in pe.sections]
        non_sus = len(set(names) & C.STANDARD_SECTIONS)
        e_text = e_data = 0.0
        for s in pe.sections:
            n = _section_name(s)
            if n == ".text":
                e_text = s.get_entropy()
            elif n == ".data":
                e_data = s.get_entropy()

        feats = {
            "NumberOfSections": fh.NumberOfSections,
            "MajorLinkerVersion": oh.MajorLinkerVersion,
            "SizeOfCode": oh.SizeOfCode,
            "SizeOfInitializedData": oh.SizeOfInitializedData,
            "AddressOfEntryPoint": oh.AddressOfEntryPoint,
            "MajorOperatingSystemVersion": oh.MajorOperatingSystemVersion,
            "MajorSubsystemVersion": oh.MajorSubsystemVersion,
            "CheckSum": oh.CheckSum,
            "Subsystem": oh.Subsystem,
            "FH_char0": int(bool(fh.Characteristics & 0x0001)),        # RELOCS_STRIPPED
            "FH_char12": int(bool(fh.Characteristics & 0x2000)),       # DLL
            "OH_DLLchar0": int(bool(oh.DllCharacteristics & 0x0040)),  # DYNAMIC_BASE
            "OH_DLLchar2": int(bool(oh.DllCharacteristics & 0x0100)),  # NX_COMPAT
            "sus_sections": len(names) - non_sus,
            "non_sus_sections": non_sus,
            "E_text": float(e_text),
            "E_data": float(e_data),
            "E_file": _entropy(data),
            "filesize": len(data),
            "fileinfo": _has_version_info(pe),
        }
        meta = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
            "machine": pefile.MACHINE_TYPE.get(fh.Machine, hex(fh.Machine)),
            "is_64bit": oh.Magic == 0x20B,
            "sections": names,
        }
    finally:
        pe.close()

    missing = [n for n in C.FEATURE_NAMES if n not in feats]
    if missing:  # defensive: extractor and config must stay in sync
        raise RuntimeError(f"Extractor did not produce: {missing}")
    return {"features": {n: feats[n] for n in C.FEATURE_NAMES}, "meta": meta}


def to_vector(features: dict) -> np.ndarray:
    return np.array([[float(features[n]) for n in C.FEATURE_NAMES]])
