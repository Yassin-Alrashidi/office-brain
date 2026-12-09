#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
عقل المكتب — سيرفر محلي صغير يدير شركة موظفين AI.

بايثون 3 فقط، من غير أي مكتبة خارجية (stdlib فقط: http.server, sqlite3, json, threading, urllib).

التشغيل:
    python server.py            الوضع العادي (محتاج Ollama)
    python server.py --demo     موديل وهمي، من غير Ollama
    python server.py --port 8080

بعد التشغيل: http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import unquote, urlparse

# ---------------------------------------------------------------- ثوابت

APP_NAME = "عقل المكتب"
APP_SUB = "شركة صغيرة كل موظفيها AI"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
ROLES_PATH = os.path.join(BASE_DIR, "roles.json")
DB_PATH = os.path.join(DATA_DIR, "company.db")

STATUS_NEW = "جديد"
STATUS_WORKING = "شغال"
STATUS_WAITING = "مستني"
STATUS_DONE = "خلص"
STATUS_FAILED = "فشل"
STATUS_ORDER = [STATUS_NEW, STATUS_WORKING, STATUS_WAITING, STATUS_DONE, STATUS_FAILED]

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".mp4": "video/mp4",
}

SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")

PLANNER_ID = "manager"

DEFAULT_CONFIG = {
    "host": "127.0.0.1",
    "port": 8000,
    "provider": {
        "type": "ollama",
        "ollama": {
            "base_url": "http://localhost:11434",
            "api_key_env": "",
            "api_key_required": False
        },
        "openai": {
            "base_url": "http://localhost:1234/v1",
            "chat_path": "chat/completions",
            "api_key_env": "OPENAI_API_KEY",
            "api_key_required": False
        }
    },
    "models": {
        "default": "llama3.1",
        "manager": "llama3.1",
        "researcher": "llama3.1",
        "designer": "llama3.1",
        "developer": "qwen2.5-coder",
        "content": "llama3.1"
    },
    "max_parallel": 3,
    "request_timeout_seconds": 240,
    "demo_step_seconds": 2.0,
    "max_tasks_kept": 30
}


def force_utf8_console() -> None:
    """على ويندوز الكونسول بيبقى cp1256/cp437، فبنخلي الإخراج UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def merge_config(base: dict, override: dict) -> dict:
    """دمج عميق: أي مفتاح في كونفيج المستخدم بيكسب، والباقي بيكمل من الافتراضي."""
    out = dict(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = merge_config(out[key], val)
        else:
            out[key] = val
    return out


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json_file(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        return data if data is not None else default
    except Exception as exc:
        print(f"تحذير: مش قادر أقرأ {os.path.basename(path)}: {exc}", flush=True)
        return default


# ---------------------------------------------------------------- الأخطاء

class ModelError(Exception):
    """الموديل رد بخطأ (مش مشكلة اتصال)."""


class ModelOffline(ModelError):
    """مش قادر أوصل للموديل أصلاً."""


# ---------------------------------------------------------------- المخزن

class Store:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except Exception:
            pass
        self._create()

    def _create(self) -> None:
        with self.lock:
            c = self.conn
            c.execute("""CREATE TABLE IF NOT EXISTS tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                prompt TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                output_dir TEXT,
                created_at TEXT NOT NULL,
                finished_at TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS subtasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                title TEXT NOT NULL,
                instruction TEXT NOT NULL,
                status TEXT NOT NULL,
                output_file TEXT,
                result_preview TEXT,
                error TEXT,
                created_at TEXT,
                started_at TEXT,
                finished_at TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL,
                task_id INTEGER,
                role TEXT)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_sub_task ON subtasks(task_id)")
            c.commit()

    def execute(self, sql: str, params=()):
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.lastrowid

    def query(self, sql: str, params=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params=()):
        rows = self.query(sql, params)
        return rows[0] if rows else None


# ---------------------------------------------------------------- الموديلات

class ProviderError(ModelError):
    """إعداد المزود ناقص أو غلط (نوع مش معروف، مفتاح ناقص)."""


def env_key(name: str):
    """بيقرأ المفتاح من متغير بيئة. المفتاح نفسه مش بيتطبع ولا بيتكتب في أي ملف."""
    name = (name or "").strip()
    if not name:
        return None
    val = os.environ.get(name, "").strip()
    return val or None


class OllamaProvider:
    """مزود Ollama المحلي."""

    label = "ollama"

    def __init__(self, cfg: dict):
        p = (cfg.get("provider") or {}).get("ollama") or {}
        self.base_url = str(p.get("base_url") or cfg.get("ollama_url")
                            or "http://localhost:11434").rstrip("/")
        self.api_key_env = str(p.get("api_key_env") or "").strip()
        self.api_key_required = bool(p.get("api_key_required", False))
        self.timeout = int(cfg.get("request_timeout_seconds") or 240)
        self.models = cfg.get("models") or {}
        self.active_model = None

    def describe(self) -> dict:
        return {
            "provider": self.label,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env or None,
            "api_key_required": self.api_key_required,
            "api_key_present": bool(env_key(self.api_key_env)),
        }

    def set_active_model(self, name) -> None:
        self.active_model = name or None

    def model_for(self, role_id: str) -> str:
        if self.active_model:
            return self.active_model
        return self.models.get(role_id) or self.models.get("default") or "llama3.1"

    def list_models(self):
        """أسماء الموديلات من المزود نفسه. لو مش قادر، بترجع ليستة فاضية."""
        if self.key_problem():
            return []
        try:
            req = urlrequest.Request(self.base_url + "/api/tags", headers=self._headers())
            with urlrequest.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        except Exception:
            return []
        out = []
        for item in (data.get("models") or []):
            name = item.get("name") or item.get("model") or ""
            if name:
                out.append(str(name))
        return out

    def key_problem(self):
        if self.api_key_required and not env_key(self.api_key_env):
            return (f"مزود {self.label} محتاج مفتاح في متغير البيئة "
                    f"{self.api_key_env or '(اسم المتغير مش محدد في config.json)'} "
                    f"وهو مش متظبط على الجهاز. اظبط المتغير وأعد تشغيل السيرفر "
                    f"(متحطش المفتاح في config.json لأنه بيتنشر على جيتهاب).")
        return None

    def _headers(self, json_body: bool = False) -> dict:
        h = {}
        if json_body:
            h["Content-Type"] = "application/json; charset=utf-8"
        key = env_key(self.api_key_env)
        if key:
            h["Authorization"] = "Bearer " + key
        return h

    def probe(self):
        problem = self.key_problem()
        if problem:
            return False, problem
        try:
            req = urlrequest.Request(self.base_url + "/api/tags", headers=self._headers())
            with urlrequest.urlopen(req, timeout=4) as resp:
                resp.read()
            return True, None
        except urlerror.HTTPError as exc:
            if exc.code in (401, 403):
                return False, (f"مزود {self.label} رفض الطلب ({exc.code}) على {self.base_url} — "
                               f"المفتاح غلط أو ناقص.")
            return False, f"مزود {self.label} رد بخطأ {exc.code} على {self.base_url}."
        except Exception as exc:
            return False, (f"مزود {self.label} مش بيرد على {self.base_url} "
                           f"({exc.__class__.__name__}). شغّل Ollama، أو غيّر provider.type "
                           f"في config.json، أو استخدم --demo.")

    def generate(self, role_id: str, prompt: str) -> str:
        problem = self.key_problem()
        if problem:
            raise ProviderError(problem)
        model = self.model_for(role_id)
        payload = {"model": model, "prompt": prompt, "stream": False,
                   "options": {"temperature": 0.4}}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urlrequest.Request(self.base_url + "/api/generate", data=data,
                                 headers=self._headers(json_body=True), method="POST")
        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except TimeoutError as exc:
            raise ModelError(f"مزود {self.label} على {self.base_url} خد وقت أطول من "
                             f"{self.timeout} ثانية وقفلت الطلب.") from exc
        except urlerror.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            if exc.code == 404:
                raise ModelError(
                    f"الموديل «{model}» مش موجود عند مزود {self.label} ({self.base_url}). "
                    f"شغّل: ollama pull {model}"
                ) from exc
            raise ModelError(f"مزود {self.label} ({self.base_url}) رجّع خطأ "
                             f"{exc.code}: {body[:200]}") from exc
        except (urlerror.URLError, OSError) as exc:
            raise ModelOffline(f"مزود {self.label} مش بيرد على {self.base_url} "
                               f"({exc.__class__.__name__}).") from exc

        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise ModelError(f"رد مزود {self.label} مش JSON صالح: {raw[:200]}") from exc
        text = (parsed.get("response") or "").strip()
        if not text:
            raise ModelError(f"مزود {self.label} رجّع رد فاضي.")
        return text


class OpenAIProvider:
    """أي سيرفر متوافق مع OpenAI: LM Studio، llama.cpp، vLLM، أو API خارجي."""

    label = "openai"

    def __init__(self, cfg: dict):
        p = (cfg.get("provider") or {}).get("openai") or {}
        self.base_url = str(p.get("base_url") or "http://localhost:1234/v1").rstrip("/")
        self.chat_path = "/" + str(p.get("chat_path") or "chat/completions").lstrip("/")
        self.api_key_env = str(p.get("api_key_env") or "OPENAI_API_KEY").strip()
        self.api_key_required = bool(p.get("api_key_required", False))
        self.timeout = int(cfg.get("request_timeout_seconds") or 240)
        self.models = cfg.get("models") or {}
        self.active_model = None

    def describe(self) -> dict:
        return {
            "provider": self.label,
            "base_url": self.base_url,
            "chat_url": self.base_url + self.chat_path,
            "api_key_env": self.api_key_env or None,
            "api_key_required": self.api_key_required,
            "api_key_present": bool(env_key(self.api_key_env)),
        }

    def set_active_model(self, name) -> None:
        self.active_model = name or None

    def model_for(self, role_id: str) -> str:
        if self.active_model:
            return self.active_model
        return self.models.get(role_id) or self.models.get("default") or "local-model"

    def list_models(self):
        """GET {base_url}/models وقراءة data[].id."""
        if self.key_problem():
            return []
        try:
            req = urlrequest.Request(self.base_url + "/models", headers=self._headers())
            with urlrequest.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
        except Exception:
            return []
        out = []
        for item in (data.get("data") or []):
            if isinstance(item, dict):
                name = item.get("id") or item.get("name") or ""
            else:
                name = str(item or "")
            if name:
                out.append(str(name))
        return out

    def key_problem(self):
        if self.api_key_required and not env_key(self.api_key_env):
            return (f"مزود {self.label} محتاج مفتاح في متغير البيئة "
                    f"{self.api_key_env or '(اسم المتغير مش محدد في config.json)'} "
                    f"وهو مش متظبط على الجهاز. اظبط المتغير وأعد تشغيل السيرفر "
                    f"(متحطش المفتاح في config.json لأنه بيتنشر على جيتهاب).")
        return None

    def _headers(self, json_body: bool = False) -> dict:
        h = {}
        if json_body:
            h["Content-Type"] = "application/json; charset=utf-8"
        key = env_key(self.api_key_env)
        if key:
            h["Authorization"] = "Bearer " + key
        return h

    def probe(self):
        problem = self.key_problem()
        if problem:
            return False, problem
        try:
            req = urlrequest.Request(self.base_url + "/models", headers=self._headers())
            with urlrequest.urlopen(req, timeout=4) as resp:
                resp.read()
            return True, None
        except urlerror.HTTPError as exc:
            if exc.code in (401, 403):
                return False, (f"مزود {self.label} رفض الطلب ({exc.code}) على {self.base_url} — "
                               f"محتاج مفتاح صح في متغير {self.api_key_env or 'OPENAI_API_KEY'}.")
            if exc.code == 404:
                return True, None  # سيرفر متوافق بس مش بيقدم /models
            return False, f"مزود {self.label} رد بخطأ {exc.code} على {self.base_url}."
        except Exception as exc:
            return False, (f"مزود {self.label} مش بيرد على {self.base_url} "
                           f"({exc.__class__.__name__}). شغّل LM Studio أو أي سيرفر متوافق، "
                           f"أو غيّر provider في config.json، أو استخدم --demo.")

    def generate(self, role_id: str, prompt: str) -> str:
        problem = self.key_problem()
        if problem:
            raise ProviderError(problem)
        model = self.model_for(role_id)
        url = self.base_url + self.chat_path
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
            "stream": False,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urlrequest.Request(url, data=data,
                                 headers=self._headers(json_body=True), method="POST")
        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except TimeoutError as exc:
            raise ModelError(f"مزود {self.label} على {self.base_url} خد وقت أطول من "
                             f"{self.timeout} ثانية وقفلت الطلب.") from exc
        except urlerror.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            if exc.code in (401, 403):
                raise ModelError(
                    f"مزود {self.label} ({self.base_url}) رفض الطلب ({exc.code}). "
                    f"المفتاح في متغير {self.api_key_env or 'OPENAI_API_KEY'} غلط أو ناقص."
                ) from exc
            if exc.code == 404:
                raise ModelError(
                    f"مسار المزود مش موجود: {url} — أو الموديل «{model}» مش موجود عنده. "
                    f"شوف اسم الموديل في LM Studio وحطه في config.json."
                ) from exc
            raise ModelError(f"مزود {self.label} ({self.base_url}) رجّع خطأ "
                             f"{exc.code}: {body[:200]}") from exc
        except (urlerror.URLError, OSError) as exc:
            raise ModelOffline(f"مزود {self.label} مش بيرد على {self.base_url} "
                               f"({exc.__class__.__name__}).") from exc

        return self._parse_chat(raw, url)

    def _parse_chat(self, raw: str, url: str) -> str:
        body = raw.strip()
        if body.startswith("data:"):
            # بعض السيرفرات بترد streaming حتى لو stream=false
            chunks = []
            for line in body.splitlines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                piece = line[5:].strip()
                if piece == "[DONE]":
                    break
                try:
                    obj = json.loads(piece)
                except Exception:
                    continue
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        chunks.append(delta["content"])
            text = "".join(chunks).strip()
            if text:
                return text
            raise ModelError(f"رد مزود {self.label} ({url}) كان streaming ومفيش نص فيه.")
        try:
            parsed = json.loads(body)
        except Exception as exc:
            raise ModelError(f"رد مزود {self.label} ({url}) مش JSON صالح: {body[:200]}") from exc
        choices = parsed.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = (msg.get("content") or choices[0].get("text") or "").strip()
        if not text:
            err = parsed.get("error")
            if err:
                raise ModelError(f"مزود {self.label} رجّع خطأ: {str(err)[:200]}")
            raise ModelError(f"مزود {self.label} ({url}) رجّع رد فاضي.")
        return text


class MisconfiguredProvider:
    """نوع مزود مش معروف في config.json — السيرفر بيشتغل بس بيقول المشكلة بوضوح."""

    def __init__(self, ptype: str, timeout: int = 30):
        self.label = ptype or "(فاضي)"
        self.base_url = ""
        self.timeout = timeout

    def describe(self) -> dict:
        return {"provider": self.label, "base_url": "",
                "api_key_env": None, "api_key_required": False, "api_key_present": False}

    def set_active_model(self, name) -> None:
        self.active_model = name or None

    def list_models(self):
        return []

    def model_for(self, role_id: str) -> str:
        return ""

    def key_problem(self):
        return self._msg()

    def _msg(self) -> str:
        return (f"provider.type = «{self.label}» مش معروف. القيم المتاحة: "
                f"\"ollama\" أو \"openai\". عدّل config.json وأعد تشغيل السيرفر.")

    def probe(self):
        return False, self._msg()

    def generate(self, role_id: str, prompt: str) -> str:
        raise ProviderError(self._msg())


def build_provider(cfg: dict, demo: bool):
    if demo:
        return DemoModel(cfg)
    provider_cfg = cfg.get("provider") or {}
    ptype = str(provider_cfg.get("type") or "ollama").strip().lower()
    if ptype == "ollama":
        return OllamaProvider(cfg)
    if ptype == "openai":
        return OpenAIProvider(cfg)
    return MisconfiguredProvider(ptype, int(cfg.get("request_timeout_seconds") or 30))


DEMO_PLAN = """{"tasks": [
  {"role": "researcher", "title": "بحث سريع في المراجع", "instruction": "اجمع أهم 5 نقاط مرجعية تخص التاسك، بمصدر أو ملاحظة لكل نقطة."},
  {"role": "designer", "title": "تصميم هيكل الشاشة", "instruction": "اقترح هيكل شاشة واضح: أقسام، ترتيب، وأين يقف المستخدم أول ما يفتح."},
  {"role": "developer", "title": "خطة تنفيذ تقنية", "instruction": "اكتب خطوات تنفيذ تقنية قابلة للشغل: ملفات، مكوّنات، وترتيب البناء."},
  {"role": "content", "title": "كتابة نصوص الواجهة", "instruction": "اكتب النصوص الظاهرة للمستخدم بالعربي: عناوين، أزرار، ورسائل الحالة."}
]}"""

DEMO_OUTPUTS = {
    "researcher": """# مخرج تجريبي — الباحث

دي نسخة من الموديل الوهمي (--demo)، مش مخرج موديل حقيقي.

## أهم النقاط
1. الهدف من التاسك لازم يتكتب في سطر واحد قبل أي شغل.
2. الجمهور المستهدف بيحدد التفاصيل، مش العكس.
3. أقل عدد خطوات بيوصل لنتيجة قابلة للاستخدام.
4. كل خطوة ليها مخرج ملموس (ملف أو قرار).
5. أي افتراض مش متأكد منه يتكتب صريح، مش يتخبى.

## ملاحظة
لما توصّل Ollama، النص ده بيتبدل بمخرج الموديل الحقيقي.""",
    "designer": """# مخرج تجريبي — المصمم

نسخة من الموديل الوهمي (--demo).

## هيكل الشاشة
- **شريط علوي:** اسم الشركة + حالة المحرك.
- **خانة التاسك:** مربع كتابة + زر «شغّل».
- **صف الموظفين:** كارت لكل موظف بحالته الحالية.
- **البورد:** أعمدة الحالات (جديد، شغال، مستني، خلص، فشل).
- **اللوج:** آخر الخطوات بالوقت.

## الترتيب البصري
الخانة فوق لأنها أول حاجة المستخدم بيعملها، والبورد في النص لأنه المتابعة الأساسية.""",
    "developer": """# مخرج تجريبي — المطور

نسخة من الموديل الوهمي (--demo).

## خطوات التنفيذ
1. `server.py` — سيرفر HTTP صغير + قاعدة SQLite.
2. `roles.json` — تعريف الموظفين ودور كل واحد.
3. `config.json` — عنوان Ollama والموديل لكل دور وحد التوازي.
4. `static/index.html` — صفحة واحدة بتسأل `/api/state` كل ثانية.
5. `outputs/` — مجلد لكل تاسك فيه ملفات الموظفين.

## ملاحظات تقنية
- كل الاتصالات بـ `urllib` من المكتبة القياسية.
- الحالات بتتخزن في SQLite، فاللوج مش بيضيع لو الصفحة اتقفلت.""",
    "content": """# مخرج تجريبي — المحتوى

نسخة من الموديل الوهمي (--demo).

## نصوص الواجهة
- **العنوان:** عقل المكتب
- **الوصف:** شركة صغيرة كل موظفيها AI
- **خانة التاسك:** «اكتب التاسك هنا…»
- **الزر:** «شغّل التاسك»
- **رسالة الانتظار:** «المدير بيقسّم التاسك…»
- **رسالة النجاح:** «خلصت. الملفات في مجلد outputs.»
- **رسالة الفشل:** «حصلت مشكلة، شوف اللوج.»
""",
    "_default": """# مخرج تجريبي

نسخة من الموديل الوهمي (--demo). مفيش مخرج حقيقي في الوضع ده.
"""
}


class DemoModel:
    """موديل وهمي بيرجع نص ثابت، عشان النظام يتجرب من غير أي مزود."""

    label = "demo"
    base_url = ""
    api_key_env = ""
    api_key_required = False

    def __init__(self, cfg: dict):
        self.delay = max(0.3, float(cfg.get("demo_step_seconds") or 2.0))
        self.models = cfg.get("models") or {}
        self.active_model = None

    def describe(self) -> dict:
        return {"provider": "demo", "base_url": "", "api_key_env": None,
                "api_key_required": False, "api_key_present": False}

    def set_active_model(self, name) -> None:
        self.active_model = name or None

    def model_for(self, role_id: str) -> str:
        return self.active_model or (self.models.get(role_id)
                                     or self.models.get("default") or "demo-model")

    def list_models(self):
        return []

    def key_problem(self):
        return None

    def probe(self):
        return True, None

    def generate(self, role_id: str, prompt: str) -> str:
        time.sleep(self.delay)
        if role_id == PLANNER_ID:
            return DEMO_PLAN
        return DEMO_OUTPUTS.get(role_id, DEMO_OUTPUTS["_default"])


# ---------------------------------------------------------------- البرومبتات

def build_planner_prompt(task_text: str, roles: dict) -> str:
    lines = []
    for rid, role in roles.items():
        if rid == PLANNER_ID:
            continue
        lines.append(f"- {rid} | {role.get('title', rid)} | {role.get('description', '')}")
    roster = "\n".join(lines) if lines else "- researcher | باحث | بحث وجمع معلومات"
    return f"""انت مدير مشروع في شركة صغيرة كل موظفيها AI.

فريقك:
{roster}

التاسك الكبيرة اللي جاتلك:
\"\"\"
{task_text}
\"\"\"

قسّمها لـ 2 إلى 4 مهام صغيرة، كل مهمة لدور واحد بس من الفريق.
المهام مش مستقلة: كل مهمة بتاخد مخرج اللي قبلها وتكمّل عليه. رتبها بالترتيب الطبيعي (بحث ← محتوى ← تصميم ← كود).

قواعد إلزامية في التعليمات اللي بتكتبها:
- الفريق شغال على موديل محلي صغير ومن غير إنترنت. ممنوع تطلب بحث سوق حقيقي أو أرقام إحصائية أو أسماء منافسين — الموديل هيألفهم. اطلب شغل إنتاجي: كتابة، هيكلة، تصميم، كود، أو تلخيص من المعلومات اللي في التاسك نفسها.
- لو التاسك ناقصة تفاصيل (اسم البراند، المدينة، الجمهور)، اكتب في التعليمات إن الموظف يستخدم [افتراض] واضح بدل ما يخترع حقائق.
- اكتب تعليمات كل مهمة كتسليم محدد: إيه الشكل النهائي اللي المفروض يطلع، وكام جزء.

رد بـ JSON فقط، بالشكل ده بالحرف:
{{"tasks": [{{"role": "designer", "title": "عنوان قصير", "instruction": "تعليمات مفصلة"}}]}}

ممنوع أي كلام قبل الـ JSON أو بعده. استخدم أسماء الأدوار زي ما هي بالإنجليزي."""



def build_worker_prompt(role: dict, task_text: str, sub: dict, prior=None) -> str:
    prior_block = ""
    if prior:
        chunks = []
        for item in prior[-3:]:
            text = (item.get("text") or "").strip()
            if len(text) > 4000:
                text = text[:4000] + "\n… (الباقي مقصوص)"
            chunks.append(
                f"--- مهمة {item.get('seq')}: {item.get('title')} "
                f"(كتبها {item.get('name')}) ---\n{text}")
        prior_block = ("\nمخرجات زمايلك اللي اتنفذت قبلك في نفس التاسك، بالترتيب:\n"
                       + "\n\n".join(chunks) + "\n")
    return f"""انت {role.get('name', 'موظف')}، {role.get('title', 'موظف')} في شركة صغيرة كل موظفيها AI.

{role.get('system', '')}

التاسك الكبيرة اللي الشركة شغالة عليها:
\"\"\"
{task_text}
\"\"\"
{prior_block}
مهمتك انت:
العنوان: {sub.get('title', '')}
التعليمات: {sub.get('instruction', '')}

قواعد ملزمة:
- لو فيه مخرجات لزمايلك فوق، دي أساس شغلك: كمّلها وابني عليها، وماتكررهاش، وماتخالفهاش.
- اكتب عربي فصيح. ممنوع تخلط كلمات إنجليزي جوه الجملة العربية؛ المصطلح الأجنبي بين قوسين لو لزم.
- ممنوع تدّعي إنك عملت بحث أو تحققت من معلومة. أي حاجة مش متأكد منها اكتبها [افتراض: ...].
- من غير مقدمات ولا كلام عن نفسك. ابدأ بالمخرج على طول.

سلّم المخرج النهائي كامل، بصيغة ماركداون منظمة (عناوين وقوايم)."""



# ---------------------------------------------------------------- العقل

def extract_json_object(text: str):
    """بيسحب أول JSON object صالح من رد الموديل، حتى لو حواليه كلام أو ```."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    start = t.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return None


def slugify(text: str, limit: int = 40) -> str:
    text = re.sub(r"[\r\n\t]+", " ", text or "")
    text = re.sub(r'[\\/:*?"<>|]+', " ", text)
    text = re.sub(r"\s+", "-", text.strip())
    text = text.strip(".-_ ")
    return (text[:limit] or "مخرج")


class Brain:
    def __init__(self, store: Store, cfg: dict, roles: dict, model, demo: bool):
        self.store = store
        self.cfg = cfg
        self.roles = roles
        self.model = model
        self.demo = demo
        self.max_parallel = max(1, int(cfg.get("max_parallel") or 3))
        self.max_tasks_kept = max(5, int(cfg.get("max_tasks_kept") or 30))
        self.engine_lock = threading.Lock()
        self.engine_online = None
        self.engine_error = None
        self.settings = load_json_file(SETTINGS_PATH, {}) or {}
        saved_model = str(self.settings.get("model") or "").strip()
        if saved_model:
            self.model.set_active_model(saved_model)

    # ---- الموديل الشغال

    def default_model(self) -> str:
        for rid in (PLANNER_ID, "default"):
            name = (self.cfg.get("models") or {}).get(rid)
            if name:
                return str(name)
        models = self.cfg.get("models") or {}
        return str(next(iter(models.values()))) if models else ""

    def active_model(self) -> str:
        return getattr(self.model, "active_model", None) or self.default_model()

    def models_payload(self) -> dict:
        """قائمة الموديلات: اللي المزود بيعرضه + اللي في config.json، من غير تكرار."""
        from_provider = []
        try:
            from_provider = [str(m) for m in (self.model.list_models() or []) if str(m).strip()]
        except Exception:
            from_provider = []
        from_config = []
        for name in (self.cfg.get("models") or {}).values():
            name = str(name or "").strip()
            if name:
                from_config.append(name)
        merged = []
        seen = set()
        for name in from_provider + from_config:
            if name not in seen:
                seen.add(name)
                merged.append(name)
        active = self.active_model()
        if active and active not in seen:
            merged.insert(0, active)
        return {
            "active": active,
            "models": merged,
            "source": "provider" if from_provider else "config",
        }

    def set_model(self, name: str) -> str:
        name = (name or "").strip()
        if not name:
            raise ValueError("اسم الموديل فاضي.")
        payload = self.models_payload()
        if name not in payload["models"]:
            available = "، ".join(payload["models"][:12]) or "(مفيش قائمة متاحة)"
            raise ValueError(f"الموديل «{name}» مش في القائمة المتاحة. المتاح: {available}")
        self.model.set_active_model(name)
        self.settings["model"] = name
        self.settings["updated_at"] = now_str()
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
                json.dump(self.settings, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            self.log(f"تحذير: الموديل اتغير بس مش قادر أكتب settings.json: {exc}", "warn")
        self.log(f"الموديل الشغال بقى «{name}» لكل الأدوار.", "ok")
        return name

    # ---- اللوج

    def log(self, message: str, level: str = "info", task_id=None, role=None) -> None:
        ts = now_str()
        try:
            self.store.execute(
                "INSERT INTO logs(ts, level, message, task_id, role) VALUES (?,?,?,?,?)",
                (ts, level, message, task_id, role),
            )
        except Exception:
            pass
        try:
            print(f"[{ts}] {message}", flush=True)
        except Exception:
            pass

    # ---- المحرك

    def engine_state(self) -> dict:
        online = True if self.demo else self.engine_online
        info = self.model.describe()
        return {
            "app": APP_NAME,
            "subtitle": APP_SUB,
            "mode": "demo" if self.demo else "live",
            "provider": info,
            "provider_label": info.get("provider") or "",
            "base_url": info.get("base_url") or "",
            "engine_online": online,
            "engine_error": self.engine_error,
            "max_parallel": self.max_parallel,
            "models": self.cfg.get("models") or {},
        }

    def ensure_engine(self) -> bool:
        if self.demo:
            return True
        with self.engine_lock:
            if self.engine_online:
                return True
            ok, err = self.model.probe()
            self.engine_online = ok
            self.engine_error = None if ok else err
            return ok

    def mark_offline(self, message: str) -> None:
        with self.engine_lock:
            self.engine_online = False
            self.engine_error = message

    # ---- إنشاء تاسك

    def create_task(self, prompt: str) -> int:
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("التاسك فاضي.")
        first_line = prompt.splitlines()[0].strip()
        title = first_line[:70] + ("…" if len(first_line) > 70 else "")
        task_id = self.store.execute(
            "INSERT INTO tasks(title, prompt, status, created_at) VALUES (?,?,?,?)",
            (title, prompt, STATUS_NEW, now_str()),
        )
        self.log(f"تاسك جديد #{task_id}: {title}", "info", task_id)
        threading.Thread(target=self._run_task, args=(task_id,), daemon=True).start()
        return task_id

    # ---- دورة حياة التاسك

    def _set_task(self, task_id: int, status: str, error=None, output_dir=None) -> None:
        if status in (STATUS_DONE, STATUS_FAILED):
            self.store.execute(
                "UPDATE tasks SET status=?, error=?, finished_at=? WHERE id=?",
                (status, error, now_str(), task_id),
            )
        elif output_dir is not None:
            self.store.execute(
                "UPDATE tasks SET status=?, output_dir=? WHERE id=?",
                (status, output_dir, task_id),
            )
        else:
            self.store.execute("UPDATE tasks SET status=? WHERE id=?", (status, task_id))

    def _run_task(self, task_id: int) -> None:
        try:
            task = self.store.one("SELECT * FROM tasks WHERE id=?", (task_id,))
            if not task:
                return
            self._set_task(task_id, STATUS_WORKING)
            if not self.ensure_engine():
                msg = self.engine_error or (
                    f"مزود {self.model.describe().get('provider')} مش جاهز.")
                self._set_task(task_id, STATUS_FAILED, error=msg)
                self.log(f"تاسك #{task_id} فشل: {msg}", "error", task_id)
                return

            self.log(f"المدير بدأ يخطط لتاسك #{task_id}", "info", task_id, PLANNER_ID)
            plan = self._make_plan(task)
            if not plan:
                self._set_task(task_id, STATUS_FAILED, error="التقسيم فشل.")
                self.log(f"تاسك #{task_id} فشل: مفيش خطة صالحة.", "error", task_id)
                return

            out_dir_name = f"task-{task_id:03d}-{slugify(task['title'])}"
            out_dir = os.path.join(OUTPUTS_DIR, out_dir_name)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "00-الخطة.json"), "w", encoding="utf-8") as fh:
                json.dump({"task": task["title"], "prompt": task["prompt"], "plan": plan},
                          fh, ensure_ascii=False, indent=2)
            self._set_task(task_id, STATUS_WORKING, output_dir=os.path.join("outputs", out_dir_name))

            subs = []
            for seq, item in enumerate(plan, start=1):
                sid = self.store.execute(
                    """INSERT INTO subtasks(task_id, seq, role, title, instruction, status, created_at)
                       VALUES (?,?,?,?,?,?,?)""",
                    (task_id, seq, item["role"], item["title"], item["instruction"],
                     STATUS_WAITING, now_str()),
                )
                subs.append(sid)
            names = "، ".join(f"{self._role_name(i['role'])}: {i['title']}" for i in plan)
            self.log(f"المدير قسّم التاسك لـ {len(plan)} مهام — {names}", "ok", task_id, PLANNER_ID)

            self._run_subtasks(subs)

            rows = self.store.query("SELECT status FROM subtasks WHERE task_id=?", (task_id,))
            done = sum(1 for r in rows if r["status"] == STATUS_DONE)
            failed = sum(1 for r in rows if r["status"] == STATUS_FAILED)
            self._write_summary(task_id, task, out_dir)

            if done == 0:
                self._set_task(task_id, STATUS_FAILED, error="كل المهام فشلت.")
                self.log(f"تاسك #{task_id} فشل: كل المهام فشلت ({failed}).", "error", task_id)
            else:
                self._set_task(task_id, STATUS_DONE)
                note = f"، {failed} فشلت" if failed else ""
                self.log(f"تاسك #{task_id} خلص: {done} مهام ناجحة{note}.", "ok", task_id)
        except Exception as exc:
            traceback.print_exc()
            self._set_task(task_id, STATUS_FAILED, error=str(exc))
            self.log(f"تاسك #{task_id} وقع بخطأ: {exc}", "error", task_id)

    # ---- التقسيم

    def _role_name(self, role_id: str) -> str:
        role = self.roles.get(role_id) or {}
        return role.get("name") or role_id

    def _make_plan(self, task: dict):
        prompt = build_planner_prompt(task["prompt"], self.roles)
        attempts = []
        for attempt in range(2):
            try:
                raw = self.model.generate(PLANNER_ID, prompt)
            except ModelOffline as exc:
                self.mark_offline(str(exc))
                self.log(f"الاتصال بالمزود قطع أثناء التقسيم: {exc}", "error", task["id"], PLANNER_ID)
                return None
            except ModelError as exc:
                self.log(f"محاولة تقسيم {attempt + 1} فشلت: {exc}", "error", task["id"], PLANNER_ID)
                attempts.append(str(exc))
                continue
            plan = self._parse_plan(raw)
            if plan:
                return plan
            self.log("رد المدير مش JSON صالح، بحاول تاني بتعليمات أشد.", "warn", task["id"], PLANNER_ID)
            prompt = (build_planner_prompt(task["prompt"], self.roles)
                      + "\n\nمهم: ردك لازم يبدأ بـ { وينتهي بـ } ومفيش أي حاجة تانية.")
            attempts.append("رد مش JSON")
        return None

    def _parse_plan(self, raw: str):
        blob = extract_json_object(raw)
        if not blob:
            return None
        try:
            data = json.loads(blob)
        except Exception:
            return None
        items = data.get("tasks") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return None
        workers = [rid for rid in self.roles.keys() if rid != PLANNER_ID]
        plan = []
        for item in items:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip()
            if role not in self.roles or role == PLANNER_ID:
                role = self._guess_role(item, workers)
            title = str(item.get("title") or "").strip() or "مهمة"
            instruction = str(item.get("instruction") or "").strip() or title
            plan.append({"role": role, "title": title[:90], "instruction": instruction[:2000]})
        plan = plan[:5]
        return plan or None

    def _guess_role(self, item: dict, workers: list) -> str:
        """لو الموديل كتب اسم دور مش موجود، بنطابقه بالكلام اللي فيه."""
        text = f"{item.get('role', '')} {item.get('title', '')} {item.get('instruction', '')}".lower()
        synonyms = {
            "researcher": ["research", "بحث", "مصادر", "معلومات", "تحليل"],
            "designer": ["design", "تصميم", "واجهة", "شكل", "ux", "ui"],
            "developer": ["develop", "كود", "برمج", "تنفيذ", "code", "backend", "frontend"],
            "content": ["content", "محتوى", "كتابة", "نص", "نصوص", "copy"],
        }
        for rid in workers:
            for word in synonyms.get(rid, []):
                if word in text:
                    return rid
        return workers[0] if workers else "researcher"

    # ---- التنفيذ

    def _run_subtasks(self, sub_ids) -> None:
        """بتنفذ المهام بالترتيب: كل موظف بيقرأ مخرجات اللي قبله قبل ما يبدأ."""
        prior = []
        for sid in sub_ids:
            sub = self.store.one("SELECT * FROM subtasks WHERE id=?", (sid,))
            if not sub:
                continue
            text = self._run_one(sid, prior)
            if text:
                role = self.roles.get(sub["role"], {})
                prior.append({
                    "seq": sub["seq"],
                    "title": sub["title"],
                    "name": role.get("name", sub["role"]),
                    "text": text,
                })

    def _run_one(self, sid: int, prior=None):
        sub = self.store.one("SELECT * FROM subtasks WHERE id=?", (sid,))
        if not sub:
            return None
        task = self.store.one("SELECT * FROM tasks WHERE id=?", (sub["task_id"],))
        role = self.roles.get(sub["role"], {})
        role_name = role.get("name", sub["role"])
        self.store.execute(
            "UPDATE subtasks SET status=?, started_at=? WHERE id=?",
            (STATUS_WORKING, now_str(), sid),
        )
        self.log(f"{role_name} بدأ: {sub['title']}", "info", sub["task_id"], sub["role"])
        try:
            out = self.model.generate(
                sub["role"], build_worker_prompt(role, task["prompt"], sub, prior))
        except ModelOffline as exc:
            self.mark_offline(str(exc))
            self._fail_sub(sid, sub, f"الاتصال بالمزود قطع: {exc}")
            return None
        except ModelError as exc:
            self._fail_sub(sid, sub, str(exc))
            return None
        except Exception as exc:  # احتياط
            self._fail_sub(sid, sub, f"خطأ غير متوقع: {exc}")
            return None

        out_dir = os.path.join(BASE_DIR, task.get("output_dir") or
                               f"outputs/task-{task['id']:03d}")
        os.makedirs(out_dir, exist_ok=True)
        filename = f"{sub['seq']:02d}-{sub['role']}-{slugify(sub['title'])}.md"
        path = os.path.join(out_dir, filename)
        header = (f"# {sub['title']}\n\n"
                  f"- الموظف: {role_name} ({role.get('title', sub['role'])})\n"
                  f"- التاسك: {task['title']}\n"
                  f"- الوقت: {now_str()}\n\n---\n\n")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(header + out + "\n")
        preview = re.sub(r"\s+", " ", out.strip())[:300]
        self.store.execute(
            """UPDATE subtasks SET status=?, output_file=?, result_preview=?, finished_at=?
               WHERE id=?""",
            (STATUS_DONE, os.path.relpath(path, BASE_DIR).replace("\\", "/"),
             preview, now_str(), sid),
        )
        self.log(f"{role_name} خلص: {sub['title']} → {filename}", "ok", sub["task_id"], sub["role"])
        return out

    def _fail_sub(self, sid: int, sub: dict, message: str) -> None:
        self.store.execute(
            "UPDATE subtasks SET status=?, error=?, finished_at=? WHERE id=?",
            (STATUS_FAILED, message[:500], now_str(), sid),
        )
        self.log(f"{self._role_name(sub['role'])} فشل في «{sub['title']}»: {message}",
                 "error", sub["task_id"], sub["role"])

    def _write_summary(self, task_id: int, task: dict, out_dir: str) -> None:
        rows = self.store.query(
            "SELECT * FROM subtasks WHERE task_id=? ORDER BY seq", (task_id,))
        lines = [f"# ملخص التاسك #{task_id}: {task['title']}", "",
                 f"- الحالة: {self.store.one('SELECT status FROM tasks WHERE id=?', (task_id,))['status']}",
                 f"- بدأ: {task['created_at']}", ""]
        for r in rows:
            mark = "✅" if r["status"] == STATUS_DONE else "❌"
            lines.append(f"{mark} {r['seq']}. {self._role_name(r['role'])} — {r['title']}")
            if r["output_file"]:
                lines.append(f"   - الملف: `{os.path.basename(r['output_file'])}`")
            if r["error"]:
                lines.append(f"   - الخطأ: {r['error']}")
        try:
            with open(os.path.join(out_dir, "99-الملخص.md"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        except Exception:
            pass

    # ---- الحالة للواجهة

    def snapshot(self) -> dict:
        tasks = self.store.query(
            "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (self.max_tasks_kept,))
        subs = self.store.query(
            """SELECT s.*, t.title AS task_title FROM subtasks s
               JOIN tasks t ON t.id = s.task_id
               ORDER BY s.id DESC LIMIT 400""")
        logs = self.store.query(
            "SELECT * FROM logs ORDER BY id DESC LIMIT 120")
        logs.reverse()
        employees = []
        for rid, role in self.roles.items():
            busy = [s for s in subs if s["role"] == rid and s["status"] == STATUS_WORKING]
            employees.append({
                "id": rid,
                "name": role.get("name", rid),
                "title": role.get("title", rid),
                "emoji": role.get("emoji", "•"),
                "color": role.get("color", "#888888"),
                "status": STATUS_WORKING if busy else "متاح",
                "working_on": busy[0]["title"] if busy else None,
                "done_count": sum(1 for s in subs if s["role"] == rid and s["status"] == STATUS_DONE),
            })
        return {
            "engine": self.engine_state(),
            "tasks": tasks,
            "subtasks": subs,
            "logs": logs,
            "employees": employees,
            "statuses": STATUS_ORDER,
            "server_time": now_str(),
        }


# ---------------------------------------------------------------- السيرفر

class Handler(BaseHTTPRequestHandler):
    server_version = "OfficeBrain/1.0"
    protocol_version = "HTTP/1.1"

    brain: Brain = None  # بيتظبط في main()

    def log_message(self, fmt, *args):  # هدوء في الكونسول
        return

    # ---- أدوات

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _json(self, data, code: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _error(self, code: int, message: str) -> None:
        self._json({"error": message}, code)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    # ---- GET

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path != "/" and path.endswith("/"):
                path = path.rstrip("/") or "/"
            if path in ("/", "/index.html"):
                return self._serve_static("index.html")
            if path == "/office":
                return self._serve_static("office.html")
            if path == "/chat":
                return self._serve_static("chat.html")
            if path == "/api/models":
                return self._json(self.brain.models_payload())
            if path == "/api/state":
                return self._json(self.brain.snapshot())
            if path.startswith("/api/task/"):
                tid = path.rsplit("/", 1)[-1]
                if not tid.isdigit():
                    return self._error(400, "رقم تاسك غير صالح.")
                task = self.brain.store.one("SELECT * FROM tasks WHERE id=?", (int(tid),))
                if not task:
                    return self._error(404, "التاسك مش موجود.")
                task["subtasks"] = self.brain.store.query(
                    "SELECT * FROM subtasks WHERE task_id=? ORDER BY seq", (int(tid),))
                return self._json(task)
            if path == "/api/output":
                rel = unquote(urlparse(self.path).query.replace("path=", "", 1))
                return self._serve_output(rel)
            if path.startswith("/outputs/"):
                return self._serve_output(path[len("/outputs/"):])
            if path.startswith("/api/"):
                return self._error(404, "مش موجود.")
            return self._serve_static(path)
        except Exception as exc:
            traceback.print_exc()
            return self._error(500, str(exc))

    # ---- POST

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/model":
                return self._post_model()
            if path != "/api/tasks":
                return self._error(404, "مش موجود.")
            raw = self._read_body().decode("utf-8", "replace").strip()
            prompt = ""
            if raw:
                try:
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        prompt = str(data.get("prompt") or data.get("task") or "")
                    else:
                        prompt = str(data)
                except Exception:
                    prompt = raw
            if not prompt.strip():
                return self._error(400, "اكتب التاسك الأول.")
            if not self.brain.ensure_engine():
                msg = self.brain.engine_error or "المحرك مش جاهز."
                return self._json({
                    "error": msg + "  (أو شغّل السيرفر بـ --demo عشان تجرب من غير مزود.)",
                    "engine": self.brain.engine_state(),
                }, 503)
            task_id = self.brain.create_task(prompt)
            return self._json({"id": task_id, "status": STATUS_NEW}, 201)
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            return self._error(500, str(exc))

    def _post_model(self) -> None:
        raw = self._read_body().decode("utf-8", "replace").strip()
        name = ""
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    name = str(data.get("model") or "")
                else:
                    name = str(data)
            except Exception:
                name = raw
        try:
            active = self.brain.set_model(name)
        except ValueError as exc:
            return self._json({"error": str(exc),
                               "models": self.brain.models_payload().get("models", [])}, 400)
        return self._json({"ok": True, "active": active})

    # ---- الملفات

    def _serve_static(self, rel: str) -> None:
        """أي ملف جوه static، مع منع الخروج بره المجلد."""
        rel = unquote(rel).replace("\\", "/").lstrip("/")
        root = os.path.normpath(STATIC_DIR)
        full = os.path.normpath(os.path.join(root, rel))
        if not (full == root or full.startswith(root + os.sep)):
            return self._error(403, "مسار مرفوض.")
        if not os.path.isfile(full):
            return self._error(404, "الملف مش موجود.")
        ctype = STATIC_TYPES.get(os.path.splitext(full)[1].lower(),
                                 "application/octet-stream")
        with open(full, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def _serve_file(self, path: str, ctype: str) -> None:
        if not os.path.exists(path):
            return self._error(404, "الملف مش موجود.")
        with open(path, "rb") as fh:
            self._send(200, fh.read(), ctype)

    def _serve_output(self, rel: str) -> None:
        rel = rel.replace("\\", "/").lstrip("/")
        if rel.startswith("outputs/"):
            rel = rel[len("outputs/"):]
        full = os.path.normpath(os.path.join(OUTPUTS_DIR, rel))
        if not full.startswith(os.path.normpath(OUTPUTS_DIR) + os.sep) and \
                full != os.path.normpath(OUTPUTS_DIR):
            return self._error(403, "مسار مرفوض.")
        if not os.path.isfile(full):
            return self._error(404, "المخرج مش موجود.")
        with open(full, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        self._send(200, text.encode("utf-8"), "text/plain; charset=utf-8")


# ---------------------------------------------------------------- التشغيل

def main() -> int:
    force_utf8_console()
    parser = argparse.ArgumentParser(description="عقل المكتب — سيرفر شركة موظفين AI")
    parser.add_argument("--demo", action="store_true",
                        help="موديل وهمي بيرجع نص ثابت (من غير Ollama)")
    parser.add_argument("--port", type=int, default=None, help="البورت (افتراضي 8000)")
    parser.add_argument("--host", default=None, help="العنوان (افتراضي 127.0.0.1)")
    parser.add_argument("--demo-delay", type=float, default=None,
                        help="ثواني تأخير الموديل الوهمي في --demo (افتراضي 2)")
    args = parser.parse_args()

    for folder in (OUTPUTS_DIR, DATA_DIR, STATIC_DIR):
        os.makedirs(folder, exist_ok=True)

    cfg = load_json_file(CONFIG_PATH, None)
    if cfg is None:
        cfg = dict(DEFAULT_CONFIG)
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"تحذير: مش قادر أكتب config.json: {exc}", flush=True)
    else:
        raw = cfg
        cfg = merge_config(DEFAULT_CONFIG, raw)
        # توافق مع كونفيج قديم كان فيه ollama_url في الجذر
        old_url = raw.get("ollama_url")
        if old_url and "base_url" not in ((raw.get("provider") or {}).get("ollama") or {}):
            cfg.setdefault("provider", {}).setdefault("ollama", {})["base_url"] = old_url

    roles = load_json_file(ROLES_PATH, {})
    if not roles:
        print("خطأ: roles.json مش موجود أو فاضي.", flush=True)
        return 1

    if args.demo_delay is not None:
        cfg["demo_step_seconds"] = args.demo_delay

    store = Store(DB_PATH)
    model = build_provider(cfg, args.demo)
    brain = Brain(store, cfg, roles, model, args.demo)
    Handler.brain = brain

    host = args.host or cfg.get("host") or "127.0.0.1"
    port = args.port or int(cfg.get("port") or 8000)

    print("=" * 56, flush=True)
    print(f"  {APP_NAME} — {APP_SUB}", flush=True)
    info = model.describe()
    print(f"  الوضع: {'تجريبي (موديل وهمي)' if args.demo else 'حقيقي'}", flush=True)
    if not args.demo:
        print(f"  المزود: {info.get('provider')}  {info.get('base_url') or ''}", flush=True)
        if info.get("api_key_env"):
            state = "متظبط" if info.get("api_key_present") else "مش متظبط"
            print(f"  المفتاح: متغير {info['api_key_env']} ({state})", flush=True)
    print(f"  افتح: http://localhost:{port}", flush=True)
    print("  اقفل بـ Ctrl+C", flush=True)
    print("=" * 56, flush=True)

    if not args.demo:
        ok = brain.ensure_engine()
        if ok:
            brain.log(f"مزود {info.get('provider')} متوصل على {info.get('base_url')}", "ok")
        else:
            brain.log(f"{brain.engine_error} — الواجهة هتقول ده.", "warn")
    else:
        brain.log("الوضع التجريبي شغال: موديل وهمي بيرجع نص ثابت.", "ok")

    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nقفلت السيرفر.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
