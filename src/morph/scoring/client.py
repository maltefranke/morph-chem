"""Bounded, persistent transport to the CPU chemistry environment."""

from __future__ import annotations

import base64
import json
import os
import queue
import signal
import subprocess
import threading
from contextlib import suppress
from pathlib import Path

from rdkit import Chem


def encode_molecule(mol):
    """Keep double-precision conformers; RDKit's default binary uses float32."""
    if mol is None:
        return None
    flags = (
        Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
    )
    return base64.b64encode(mol.ToBinary(flags)).decode()


class ScoringClient:
    """Use lossless RDKit binary molecules; never serialize Torch across envs."""

    def __init__(self, python, config, *, timeout=600):
        self.timeout = timeout
        self.messages = queue.Queue()
        env = dict(os.environ)
        source = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        self.process = subprocess.Popen(
            [str(python), "-u", "-m", "morph.scoring.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
            start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.identity = self.request({"command": "init", "config": config})
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self.process.stdout:
            if line.startswith("MORPH_RESULT "):
                self.messages.put(line.removeprefix("MORPH_RESULT "))
        self.messages.put(None)

    def request(self, payload):
        """Fail an unhealthy worker explicitly, preserving the attempt denominator."""
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.process.stdin.flush()
        try:
            message = self.messages.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"Scoring worker exceeded {self.timeout}s") from exc
        if message is None:
            raise RuntimeError(f"Scoring worker exited: {self.process.poll()}")
        response = json.loads(message)
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    def score(self, mols, *, group_size=None, **options):
        """Return per-attempt measurements and optionally grouped rank rewards."""
        payload = {
            "command": "score",
            "mols": [encode_molecule(mol) for mol in mols],
            "options": options,
        }
        if group_size is not None:
            payload["group_size"] = group_size
        return self.request(payload)

    def close(self):
        """Release the worker on success, failure or cancellation."""
        if self.process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.reader.join(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()

    def __enter__(self):
        """Return the initialized worker client."""
        return self

    def __exit__(self, *_):
        """Terminate the owned worker on every exit path."""
        self.close()
