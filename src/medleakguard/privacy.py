# SPDX-License-Identifier: Apache-2.0
"""Privacy-preserving identifiers and exported manifests."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
from contextlib import suppress
from pathlib import Path
from typing import cast

import pandas as pd

from medleakguard.config import PrivacyConfig


class PrivacyGuard:
    """Pseudonymize identifiers without exposing the HMAC key."""

    def __init__(self, config: PrivacyConfig, run_dir: Path) -> None:
        self.config = config
        self.run_dir = run_dir
        self.generated_key = False
        self.key = self._load_key() if config.mode == "hash" else b""

    def _load_key(self) -> bytes:
        from_environment = os.environ.get("MEDLEAKGUARD_ID_KEY")
        if from_environment:
            return from_environment.encode("utf-8")
        private_dir = self.run_dir / ".private"
        private_dir.mkdir(parents=True, exist_ok=True)
        key_file = private_dir / "id_key"
        if key_file.exists():
            return key_file.read_bytes()
        key = secrets.token_bytes(32)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(key_file, flags, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(key)
        with suppress(OSError):
            os.chmod(key_file, stat.S_IRUSR | stat.S_IWUSR)
        self.generated_key = True
        return key

    def token(self, value: object, prefix: str = "id") -> str:
        """Return a stable display token under the configured privacy mode."""

        missing = (
            value is None
            or value is pd.NA
            or value is pd.NaT
            or (isinstance(value, float) and value != value)
        )
        if missing or str(value) == "":
            return ""
        text = str(value)
        if self.config.mode == "plain":
            return text
        if self.config.mode == "drop":
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            return f"{prefix}_dropped_{digest}"
        digest = hmac.new(self.key, text.encode("utf-8"), hashlib.sha256).hexdigest()[:20]
        return f"{prefix}_{digest}"

    def sanitize_manifest(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return an export-safe copy of the canonical manifest."""

        result = frame.copy()
        for column in self.config.identifier_columns:
            if column in result:
                prefix = column.removesuffix("_id") or "id"
                if self.config.mode == "drop" and column != "sample_id":
                    result[column] = pd.NA
                else:
                    result[column] = result[column].map(
                        lambda value, p=prefix: self.token(value, p)
                    )
        for column in ("parent_sample_id", "derived_from"):
            if column in result:
                result[column] = result[column].map(lambda value: self.token(value, "sample"))
        if "path" in result and not self.config.export_paths:
            result["path"] = result["path"].map(lambda value: self.token(value, "path"))
        return cast(pd.DataFrame, result)
