#!/usr/bin/env python3
"""Zero-dependency PC console server for steel_defect_deploy_cpp v2.1.

Speaks the 6-byte big-endian frame header + flat JSON payload protocol,
monitors devices with a dynamic 3x heartbeat watchdog, persists telemetry to
SQLite (WAL mode, batched commits), and accepts interactive control commands.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import selectors
import signal
import socket
import sqlite3
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
HEADER_STRUCT = struct.Struct("!IBB")
HEADER_SIZE = HEADER_STRUCT.size
MAX_FRAME_SIZE = 65536
MAX_TX_BUFFER_BYTES = 256 * 1024

MSG_DETECTION_EVENT = 0x01
MSG_HEARTBEAT_METRICS = 0x02
MSG_CMD_SET_CONFIG = 0x10
MSG_CMD_TRIGGER_SNAPSHOT = 0x11
MSG_CMD_GET_STATUS = 0x12
MSG_CMD_ACK = 0x20

VALID_MSG_TYPES = frozenset({
    MSG_DETECTION_EVENT,
    MSG_HEARTBEAT_METRICS,
    MSG_CMD_SET_CONFIG,
    MSG_CMD_TRIGGER_SNAPSHOT,
    MSG_CMD_GET_STATUS,
    MSG_CMD_ACK,
})

MSG_TYPE_NAMES = {
    MSG_DETECTION_EVENT: "DETECTION_EVENT",
    MSG_HEARTBEAT_METRICS: "HEARTBEAT_METRICS",
    MSG_CMD_SET_CONFIG: "SET_CONFIG",
    MSG_CMD_TRIGGER_SNAPSHOT: "SNAPSHOT",
    MSG_CMD_GET_STATUS: "GET_STATUS",
    MSG_CMD_ACK: "CMD_ACK",
}


class ProtocolError(ValueError):
    """Raised when an incoming TCP frame violates the v2.1 protocol."""


def _reject_json_constant(token: str) -> Any:
    raise ProtocolError(f"Non-finite JSON constant rejected: {token}")


def encode_frame(msg_type: int, payload: dict[str, Any]) -> bytes:
    """Encode a protocol frame with 6-byte big-endian header and flat JSON body."""
    if msg_type not in VALID_MSG_TYPES:
        raise ValueError(f"Invalid message type: 0x{msg_type:02x}")
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) > MAX_FRAME_SIZE:
        raise ValueError(f"Frame payload exceeds {MAX_FRAME_SIZE} bytes: {len(body)}")
    return HEADER_STRUCT.pack(len(body), msg_type, PROTOCOL_VERSION) + body


class FrameDecoder:
    """Incremental decoder handling sticky packets and partial TCP reads."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> None:
        if data:
            self._buf.extend(data)

    def next_frame(self) -> tuple[int, dict[str, Any]] | None:
        if len(self._buf) < HEADER_SIZE:
            return None
        body_len, msg_type, version = HEADER_STRUCT.unpack_from(self._buf, 0)
        if version != PROTOCOL_VERSION:
            raise ProtocolError(f"Unsupported protocol version: {version}")
        if msg_type not in VALID_MSG_TYPES:
            raise ProtocolError(f"Unknown message type: 0x{msg_type:02x}")
        if body_len > MAX_FRAME_SIZE:
            raise ProtocolError(f"Payload too large: {body_len} > {MAX_FRAME_SIZE}")
        total = HEADER_SIZE + body_len
        if len(self._buf) < total:
            return None

        raw_body = bytes(self._buf[HEADER_SIZE:total])
        del self._buf[:total]
        try:
            obj = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(obj, dict):
            raise ProtocolError("JSON payload must be an object")
        return msg_type, obj


class TelemetryStore:
    """SQLite WAL store with batched commits (single-thread event-loop ownership)."""

    def __init__(
        self,
        db_path: str,
        commit_interval_sec: float = 1.0,
        batch_size: int = 50,
    ) -> None:
        path = Path(db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._init_schema()

        self._commit_interval_sec = max(0.1, commit_interval_sec)
        self._batch_size = max(1, batch_size)
        self._in_tx = False
        self._pending_writes = 0
        self._last_commit_mono = time.monotonic()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS defect_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                frame_id INTEGER NOT NULL,
                ts_ms INTEGER NOT NULL,
                infer_ms REAL NOT NULL,
                defect_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_device_ts
                ON defect_events (device_id, ts_ms);

            CREATE TABLE IF NOT EXISTS device_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                fps REAL NOT NULL,
                p50_ms REAL NOT NULL,
                p95_ms REAL NOT NULL,
                p99_ms REAL NOT NULL,
                rss_mb REAL NOT NULL,
                proc_cpu_pct REAL NOT NULL,
                sys_cpu_pct REAL NOT NULL,
                soc_temp_c REAL NOT NULL,
                dropped_total INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_metrics_device_ts
                ON device_metrics (device_id, ts_ms);

            CREATE TABLE IF NOT EXISTS command_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                cmd_id INTEGER NOT NULL,
                cmd_type TEXT NOT NULL,
                req_json TEXT NOT NULL,
                ack_ok INTEGER,
                ack_msg TEXT,
                ts_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cmd_device_id
                ON command_audit (device_id, cmd_id);
            """
        )

    def _begin_if_needed(self) -> None:
        if not self._in_tx:
            self._conn.execute("BEGIN")
            self._in_tx = True

    def insert_event(self, payload: dict[str, Any]) -> None:
        self._begin_if_needed()
        self._conn.execute(
            """
            INSERT INTO defect_events (
                device_id, frame_id, ts_ms, infer_ms, defect_count, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(payload.get("device_id", "unknown")),
                int(payload.get("frame_id", 0)),
                int(payload.get("ts_ms", 0)),
                float(payload.get("infer_ms", 0.0)),
                int(payload.get("defect_count", 0)),
                json.dumps(payload, separators=(",", ":"), allow_nan=False),
            ),
        )
        self._pending_writes += 1

    def insert_metrics(self, payload: dict[str, Any]) -> None:
        self._begin_if_needed()
        self._conn.execute(
            """
            INSERT INTO device_metrics (
                device_id, ts_ms, fps, p50_ms, p95_ms, p99_ms,
                rss_mb, proc_cpu_pct, sys_cpu_pct, soc_temp_c, dropped_total
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(payload.get("device_id", "unknown")),
                int(payload.get("ts_ms", 0)),
                float(payload.get("fps", 0.0)),
                float(payload.get("p50_ms", 0.0)),
                float(payload.get("p95_ms", 0.0)),
                float(payload.get("p99_ms", 0.0)),
                float(payload.get("rss_mb", 0.0)),
                float(payload.get("proc_cpu_pct", 0.0)),
                float(payload.get("sys_cpu_pct", 0.0)),
                float(payload.get("soc_temp_c", -1.0)),
                int(payload.get("dropped_total", 0)),
            ),
        )
        self._pending_writes += 1

    def insert_command(
        self,
        device_id: str,
        cmd_id: int,
        cmd_type: str,
        req_payload: dict[str, Any],
    ) -> None:
        self._begin_if_needed()
        self._conn.execute(
            """
            INSERT INTO command_audit (
                device_id, cmd_id, cmd_type, req_json, ack_ok, ack_msg, ts_ms
            ) VALUES (?, ?, ?, ?, NULL, NULL, ?)
            """,
            (
                device_id,
                cmd_id,
                cmd_type,
                json.dumps(req_payload, separators=(",", ":"), allow_nan=False),
                int(time.time() * 1000),
            ),
        )
        self._pending_writes += 1

    def update_command_ack(
        self,
        device_id: str,
        cmd_id: int,
        ok: bool,
        msg: str,
    ) -> None:
        self._begin_if_needed()
        self._conn.execute(
            """
            UPDATE command_audit
            SET ack_ok = ?, ack_msg = ?
            WHERE device_id = ? AND cmd_id = ?
            """,
            (1 if ok else 0, msg, device_id, cmd_id),
        )
        self._pending_writes += 1

    def maybe_commit(self, force: bool = False) -> None:
        if not self._in_tx:
            return
        now = time.monotonic()
        if (
            force
            or self._pending_writes >= self._batch_size
            or (now - self._last_commit_mono) >= self._commit_interval_sec
        ):
            self._conn.execute("COMMIT")
            self._in_tx = False
            self._pending_writes = 0
            self._last_commit_mono = now

    def close(self) -> None:
        self.maybe_commit(force=True)
        self._conn.close()


@dataclass(eq=False)
class ClientConn:
    sock: socket.socket
    addr: tuple[Any, ...]
    decoder: FrameDecoder = field(default_factory=FrameDecoder)
    tx_buf: bytearray = field(default_factory=bytearray)
    device_id: str | None = None


@dataclass
class DeviceState:
    device_id: str
    online: bool = True
    last_seen_mono: float = 0.0
    metrics_interval_ms: int = 2000
    last_metrics: dict[str, Any] = field(default_factory=dict)
    conn: ClientConn | None = None


class EdgeConsoleServer:
    """Non-blocking multi-device telemetry server and interactive CLI controller."""

    def __init__(
        self,
        host: str,
        port: int,
        db_path: str,
        commit_interval_sec: float = 1.0,
        batch_size: int = 50,
        quiet_events: bool = False,
        enable_stdin: bool = True,
    ) -> None:
        self._host = host
        self._port = port
        self._quiet_events = quiet_events
        self._enable_stdin = enable_stdin

        self._store = TelemetryStore(
            db_path=db_path,
            commit_interval_sec=commit_interval_sec,
            batch_size=batch_size,
        )
        self._selector = selectors.DefaultSelector()
        self._listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen_sock.bind((self._host, self._port))
        self._listen_sock.listen(32)
        self._listen_sock.setblocking(False)
        self._selector.register(self._listen_sock, selectors.EVENT_READ, data=None)

        self._devices: dict[str, DeviceState] = {}
        self._conns: set[ClientConn] = set()
        self._next_cmd_id = 1
        self._stop_event = threading.Event()
        self._cmd_queue: queue.Queue[str] = queue.Queue()

    @property
    def bound_port(self) -> int:
        return int(self._listen_sock.getsockname()[1])

    @property
    def devices(self) -> dict[str, DeviceState]:
        return self._devices

    def _emit(self, text: str) -> None:
        print(text, flush=True)

    def _update_conn_events(self, conn: ClientConn) -> None:
        events = selectors.EVENT_READ | (selectors.EVENT_WRITE if conn.tx_buf else 0)
        try:
            self._selector.modify(conn.sock, events, data=conn)
        except KeyError:
            pass

    def _queue_frame(self, conn: ClientConn, msg_type: int, payload: dict[str, Any]) -> bool:
        frame = encode_frame(msg_type, payload)
        if len(conn.tx_buf) + len(frame) > MAX_TX_BUFFER_BYTES:
            self._emit(f"[WARN] TX buffer cap exceeded for {conn.device_id or conn.addr}, closing")
            self._close_conn(conn, mark_offline=True)
            return False
        conn.tx_buf.extend(frame)
        self._update_conn_events(conn)
        return True

    def _close_conn(self, conn: ClientConn, mark_offline: bool = False) -> None:
        if conn not in self._conns:
            return
        self._conns.discard(conn)
        try:
            self._selector.unregister(conn.sock)
        except (KeyError, ValueError):
            pass
        try:
            conn.sock.close()
        except OSError:
            pass

        if conn.device_id and conn.device_id in self._devices:
            dev = self._devices[conn.device_id]
            if dev.conn is conn:
                dev.conn = None
                if mark_offline and dev.online:
                    dev.online = False
                    self._emit(f"[DISCONNECT] {dev.device_id} disconnected (OFFLINE)")

    def _accept_clients(self) -> None:
        while True:
            try:
                csock, addr = self._listen_sock.accept()
            except BlockingIOError:
                break
            except OSError:
                break
            csock.setblocking(False)
            conn = ClientConn(sock=csock, addr=addr)
            self._conns.add(conn)
            self._selector.register(csock, selectors.EVENT_READ, data=conn)

    def _touch_device(self, device_id: str, conn: ClientConn, interval_ms: int | None = None) -> DeviceState:
        now = time.monotonic()
        dev = self._devices.get(device_id)
        if dev is None:
            dev = DeviceState(
                device_id=device_id,
                online=True,
                last_seen_mono=now,
                metrics_interval_ms=interval_ms if interval_ms and interval_ms >= 500 else 2000,
                conn=conn,
            )
            self._devices[device_id] = dev
            self._emit(f"[REGISTER] {device_id} ONLINE from {conn.addr[0]}:{conn.addr[1]}")
        else:
            if dev.conn is not None and dev.conn is not conn:
                old_conn = dev.conn
                old_conn.device_id = None
                self._close_conn(old_conn, mark_offline=False)
            if not dev.online:
                self._emit(f"[ONLINE] {device_id} reconnected from {conn.addr[0]}:{conn.addr[1]}")
            dev.online = True
            dev.last_seen_mono = now
            dev.conn = conn
            if interval_ms is not None and interval_ms >= 500:
                dev.metrics_interval_ms = interval_ms

        conn.device_id = device_id
        return dev

    def _handle_frame(self, conn: ClientConn, msg_type: int, payload: dict[str, Any]) -> None:
        device_id = str(payload.get("device_id", "")).strip()
        if not device_id:
            self._emit(f"[WARN] Dropping frame 0x{msg_type:02x} without device_id from {conn.addr}")
            return

        if msg_type == MSG_HEARTBEAT_METRICS:
            raw_interval = payload.get("metrics_interval_ms")
            interval_ms = int(raw_interval) if isinstance(raw_interval, int) else None
            dev = self._touch_device(device_id, conn, interval_ms=interval_ms)
            dev.last_metrics = payload
            self._store.insert_metrics(payload)
            self._emit(
                f"[HEARTBEAT] {device_id} "
                f"fps={float(payload.get('fps', 0.0)):.2f} "
                f"p50={float(payload.get('p50_ms', 0.0)):.2f}ms "
                f"p99={float(payload.get('p99_ms', 0.0)):.2f}ms "
                f"rss={float(payload.get('rss_mb', 0.0)):.2f}MB "
                f"cpu={float(payload.get('proc_cpu_pct', 0.0)):.1f}%/{float(payload.get('sys_cpu_pct', 0.0)):.1f}% "
                f"temp={float(payload.get('soc_temp_c', -1.0)):.1f}C "
                f"drop={int(payload.get('dropped_total', 0))} "
                f"intv={dev.metrics_interval_ms}ms "
                f"save={payload.get('save_images')}"
            )
            return

        self._touch_device(device_id, conn)

        if msg_type == MSG_DETECTION_EVENT:
            self._store.insert_event(payload)
            if not self._quiet_events:
                self._emit(
                    f"[EVENT] {device_id} frame={payload.get('frame_id')} "
                    f"defects={payload.get('defect_count')} "
                    f"infer={float(payload.get('infer_ms', 0.0)):.2f}ms "
                    f"name={payload.get('frame_name', '')}"
                )
            return

        if msg_type == MSG_CMD_ACK:
            cmd_id = int(payload.get("cmd_id", 0))
            ok = bool(payload.get("ok", False))
            msg = str(payload.get("msg", ""))
            self._store.update_command_ack(device_id, cmd_id, ok, msg)
            status = "OK" if ok else "FAIL"
            self._emit(
                f"[ACK] {device_id} cmd={cmd_id} {status} msg={msg} "
                f"conf={payload.get('conf_override')} iou={payload.get('iou_override')} "
                f"save={payload.get('save_images')} intv={payload.get('metrics_interval_ms')}ms"
            )

    def _on_readable(self, conn: ClientConn) -> None:
        try:
            chunk = conn.sock.recv(4096)
        except BlockingIOError:
            return
        except OSError:
            self._close_conn(conn, mark_offline=True)
            return
        if not chunk:
            self._close_conn(conn, mark_offline=True)
            return

        conn.decoder.feed(chunk)
        while conn in self._conns:
            try:
                frame = conn.decoder.next_frame()
            except ProtocolError as exc:
                self._emit(f"[WARN] Protocol error from {conn.device_id or conn.addr}: {exc}")
                self._close_conn(conn, mark_offline=True)
                return
            if frame is None:
                break
            self._handle_frame(conn, frame[0], frame[1])

    def _on_writable(self, conn: ClientConn) -> None:
        if not conn.tx_buf:
            self._update_conn_events(conn)
            return
        try:
            sent = conn.sock.send(conn.tx_buf)
        except BlockingIOError:
            return
        except OSError:
            self._close_conn(conn, mark_offline=True)
            return
        if sent > 0:
            del conn.tx_buf[:sent]
        self._update_conn_events(conn)

    def check_watchdogs(self) -> None:
        """Mark devices OFFLINE if silent longer than 3x their reported metrics_interval_ms."""
        now = time.monotonic()
        for dev in list(self._devices.values()):
            if not dev.online:
                continue
            timeout_sec = max(1.5, 3.0 * (dev.metrics_interval_ms / 1000.0))
            elapsed = now - dev.last_seen_mono
            if elapsed > timeout_sec:
                dev.online = False
                self._emit(
                    f"[WATCHDOG] {dev.device_id} OFFLINE "
                    f"(silent {elapsed:.2f}s > 3x timeout {timeout_sec:.2f}s)"
                )
                if dev.conn is not None:
                    self._close_conn(dev.conn, mark_offline=False)

    def _send_command(self, device_id: str, msg_type: int, extra: dict[str, Any] | None = None) -> bool:
        dev = self._devices.get(device_id)
        if dev is None or not dev.online or dev.conn is None:
            self._emit(f"[CMD_ERR] device '{device_id}' is not online")
            return False
        cmd_id = self._next_cmd_id
        self._next_cmd_id += 1
        payload: dict[str, Any] = {"cmd_id": cmd_id}
        if extra:
            payload.update(extra)
        self._store.insert_command(
            device_id=device_id,
            cmd_id=cmd_id,
            cmd_type=MSG_TYPE_NAMES.get(msg_type, f"0x{msg_type:02x}"),
            req_payload=payload,
        )
        ok = self._queue_frame(dev.conn, msg_type, payload)
        if ok:
            self._emit(f"[CMD_SENT] {device_id} cmd={cmd_id} type={MSG_TYPE_NAMES[msg_type]} {payload}")
        return ok

    def process_command(self, raw_line: str) -> bool:
        """Process one console command. Returns False when exiting."""
        parts = raw_line.strip().split()
        if not parts:
            return True
        op = parts[0].lower()

        if op in ("quit", "exit"):
            self._stop_event.set()
            return False

        if op == "help":
            self._emit(
                "Commands: list | conf <dev> <0.01-0.99> | iou <dev> <0.05-0.95> | "
                "reset <dev> | interval <dev> <>=500> | save <dev> <on|off> | "
                "snap <dev> | status <dev> | quit"
            )
            return True

        if op == "list":
            if not self._devices:
                self._emit("[DEVICES] none")
                return True
            now = time.monotonic()
            for dev in sorted(self._devices.values(), key=lambda d: d.device_id):
                state = "ONLINE" if dev.online else "OFFLINE"
                age = max(0.0, now - dev.last_seen_mono)
                self._emit(
                    f"[DEVICE] {dev.device_id} {state} age={age:.1f}s "
                    f"intv={dev.metrics_interval_ms}ms "
                    f"fps={float(dev.last_metrics.get('fps', 0.0)):.2f} "
                    f"p99={float(dev.last_metrics.get('p99_ms', 0.0)):.2f}ms"
                )
            return True

        if op == "conf" and len(parts) == 3:
            try:
                val = float(parts[2])
            except ValueError:
                self._emit("[CMD_ERR] conf must be a number in [0.01, 0.99]")
                return True
            if not math.isfinite(val) or val < 0.01 or val > 0.99:
                self._emit("[CMD_ERR] conf must be finite and in [0.01, 0.99]")
                return True
            self._send_command(parts[1], MSG_CMD_SET_CONFIG, {"conf": round(val, 4)})
            return True

        if op == "iou" and len(parts) == 3:
            try:
                val = float(parts[2])
            except ValueError:
                self._emit("[CMD_ERR] iou must be a number in [0.05, 0.95]")
                return True
            if not math.isfinite(val) or val < 0.05 or val > 0.95:
                self._emit("[CMD_ERR] iou must be finite and in [0.05, 0.95]")
                return True
            self._send_command(parts[1], MSG_CMD_SET_CONFIG, {"iou": round(val, 4)})
            return True

        if op == "interval" and len(parts) == 3:
            try:
                val_ms = int(parts[2])
            except ValueError:
                self._emit("[CMD_ERR] interval must be an integer >= 500")
                return True
            if val_ms < 500:
                self._emit("[CMD_ERR] interval must be >= 500")
                return True
            self._send_command(parts[1], MSG_CMD_SET_CONFIG, {"metrics_interval_ms": val_ms})
            return True

        if op == "reset" and len(parts) == 2:
            self._send_command(parts[1], MSG_CMD_SET_CONFIG, {"reset_thresholds": True})
            return True

        if op == "save" and len(parts) == 3:
            mode = parts[2].lower()
            if mode not in ("on", "off"):
                self._emit("[CMD_ERR] save argument must be 'on' or 'off'")
                return True
            self._send_command(parts[1], MSG_CMD_SET_CONFIG, {"save_images": mode == "on"})
            return True

        if op == "snap" and len(parts) == 2:
            self._send_command(parts[1], MSG_CMD_TRIGGER_SNAPSHOT)
            return True

        if op == "status" and len(parts) == 2:
            self._send_command(parts[1], MSG_CMD_GET_STATUS)
            return True

        self._emit(f"[CMD_ERR] Unknown or malformed command: {raw_line.strip()} (type 'help')")
        return True

    def poll_once(self, timeout_sec: float = 0.1) -> None:
        """Run a single selector, command queue, watchdog, and SQLite commit tick."""
        events = self._selector.select(timeout=timeout_sec)
        for key, mask in events:
            if key.data is None:
                self._accept_clients()
            else:
                conn: ClientConn = key.data
                if mask & selectors.EVENT_READ:
                    self._on_readable(conn)
                if conn in self._conns and (mask & selectors.EVENT_WRITE):
                    self._on_writable(conn)

        while not self._cmd_queue.empty():
            try:
                line = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if not self.process_command(line):
                break

        self.check_watchdogs()
        self._store.maybe_commit(force=False)

    def _stdin_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except OSError:
                break
            if not line:
                break
            self._cmd_queue.put(line)

    def run(self) -> None:
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_event.set()

        try:
            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)
        except ValueError:
            pass

        self._emit(
            f"[CONSOLE] Listening on {self._host}:{self.bound_port} (protocol v{PROTOCOL_VERSION})"
        )
        if self._enable_stdin:
            threading.Thread(target=self._stdin_worker, daemon=True).start()
            self._emit("[CONSOLE] Type 'help' for interactive commands.")

        try:
            while not self._stop_event.is_set():
                self.poll_once(timeout_sec=0.1)
        finally:
            self.close()

    def close(self) -> None:
        for conn in list(self._conns):
            self._close_conn(conn, mark_offline=False)
        try:
            self._selector.unregister(self._listen_sock)
        except (KeyError, ValueError):
            pass
        self._selector.close()
        try:
            self._listen_sock.close()
        except OSError:
            pass
        self._store.close()
        self._emit("[CONSOLE] Shutdown complete, SQLite committed.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PC telemetry & control console for steel_defect_deploy_cpp v2.1"
    )
    parser.add_argument("--host", default="0.0.0.0", help="Listen IP (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9000, help="Listen TCP port (default: 9000)")
    parser.add_argument("--db", default="./edge_telemetry.db", help="SQLite DB path")
    parser.add_argument(
        "--commit-interval", type=float, default=1.0, help="SQLite commit interval seconds"
    )
    parser.add_argument(
        "--commit-batch", type=int, default=50, help="SQLite commit write batch threshold"
    )
    parser.add_argument(
        "--quiet-events", action="store_true", help="Suppress per-event console printing"
    )
    parser.add_argument(
        "--no-stdin", action="store_true", help="Disable interactive stdin reader"
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    server = EdgeConsoleServer(
        host=args.host,
        port=args.port,
        db_path=args.db,
        commit_interval_sec=args.commit_interval,
        batch_size=args.commit_batch,
        quiet_events=args.quiet_events,
        enable_stdin=not args.no_stdin,
    )
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
