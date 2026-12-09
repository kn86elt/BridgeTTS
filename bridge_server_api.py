"""
bridge_server.py  –  WebUI版 bridge3.py
依存: fastapi uvicorn openai python-multipart

起動:
    uvicorn bridge_server:app --host 0.0.0.0 --port 8000 --reload
"""

import os, subprocess, time, re, threading, queue, asyncio, json, zipfile, shutil, urllib.parse, tempfile, uuid, copy, hashlib
from pathlib import Path
from openai import OpenAI
from fastapi import FastAPI, HTTPException, Body, Request
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, model_validator
from gradio_client import Client, handle_file
from PIL import Image
from game_mode import GameEngine, GameError
from game_mode.llm import OpenAIGameLLM, REASONING_OFF_BODY, strip_reasoning
from game_mode.transcript import GameTranscriptWriter
from game_mode.saves import GameSaveStore
import acting
import io
import math
import webbrowser
import base64
import wave
import urllib.request as _urllib_req
import urllib.error as _urllib_err
from concurrent.futures import ThreadPoolExecutor

# --- 設定ファイル ---
SETTINGS_FILE = "bridge_settings.json"
VOICE_SOURCE_FILE = "character_voice.json"
VOICE_SOURCE_MODES = ("auto", "dedicated", "common", "reference")
VOICE_SOURCE_PROFILES = ("v2", "v3", "v4", "v5")
TTS_CONFIG_FILE = "tts_config.json"   # TTS詳細設定の外部ファイル

PROMPTS_DIR = "prompts"

DEFAULT_SETTINGS = {
    "tts_batch_size": 0,      # TTSに投げる文章数 (0=すべて)
    "tts_split_chars": "。！？?!♪♫☆★",  # 文末とみなす文字(この直後で文を区切る)
    "dark_mode": False,
    "blur_mode": True,
    "tts_enabled": True,
    "bg_enabled": True,
    # システムプロンプト設定
    "system_prompt_file": "base_system_prompt.txt",   # 初回デフォルト
    "system_prompt_after_char": False,  # True=キャラクタープロンプトの後ろにシステムプロンプトを配置
    "user_slots": ["", "", "", "", ""],  # ユーザー編集スロット x5
    "active_user_slot": -1,             # 使用中のユーザースロット (-1=なし)
    "slot_and_file": False,             # True=スロットとファイルを同時適用
    # ダウンロード設定
    "ffmpeg_to_mp3": False,        # True=ダウンロード時にMP3変換
    "ffmpeg_path_enabled": False,  # True=ffmpegパスを手動指定
    "ffmpeg_path": "",             # ffmpeg実行ファイルのパス
    # 表示設定
    "bubble_alpha": 0.25,          # 吹き出し背景の不透明度 (0.0〜1.0)
    "text_shadow": False,          # True=メッセージテキストにシャドウ付与
    "bubble_blur": True,           # True=吹き出し背景にぼかしエフェクト
    # キャラクター読み出し設定
    "char_dir_also_default": False, # True=CHAR_DIR設定時もデフォルトフォルダを追加で読み込む
    # LLM接続設定（永続化）
    "llm_use_env":  False,         # True=環境変数LLM_API_URLを優先使用
    "llm_preset":   "lm-studio",   # 選択中のプリセットID
    "llm_host":     "localhost",   # LLMサーバのホスト/IP
    "llm_port":     1234,          # LLMサーバのポート
    "llm_path":     "/v1",         # APIパス
    "llm_api_key":  "lm-studio",   # APIキー (ローカルサーバ用ダミーキー等)
    "llm_model":    "",            # モデル名 (空="local-model"フォールバック)
    "llm_temperature":      "",    # 生成温度 (空=サーバ既定, 0〜2)
    "llm_presence_penalty": "",    # 反復抑制 (空=サーバ既定, -2〜2)
    "llm_thinking":         "off", # LLMの思考: "off"=アプリから止める / "server"=サーバの設定に従う
    "llm_load_exclusive":   True,  # True=モデルのロード前に他のロード済みモデルをアンロードする
    # TTS接続設定（永続化）
    "tts_use_env":  False,         # True=環境変数TTS_API_URLを優先使用
    "tts_host":     "localhost",   # TTSサーバのホスト/IP
    "tts_port":     7860,          # TTSサーバのポート
    # ボイスデザイン（VoiceDesign）接続設定（永続化）
    "vd_host":      "localhost",   # VoiceDesign用Gradioアプリのホスト/IP
    "vd_port":      7861,          # VoiceDesign用Gradioアプリのポート（Irodori-TTSの推奨値）
    "vd_server":    "tts",         # ボイスデザインで使うサーバー "tts"=会話用サーバー（v5のみ） / "vd"=上の接続先
    # 接続の共通設定
    "localhost_as_ipv4": True,     # True=接続先の localhost を 127.0.0.1 に読み替える（IPv6解決による接続の遅れを避ける）
    # 参照音声なしキャラのTTS動作
    "no_voice_mode": "off",        # "off"=音声オフで使用 / "default_voice"=デフォルト音声で使用
    "tts_api_version": "auto",     # "auto"=自動検出 / "v2" / "v3" / "v4"
    "acting_style": "tags",        # "tags"=v5タグ / "emoji"=絵文字
    # テキスト読み上げ（ファイル/ペースト）設定
    "tts_file_batch_size": 2,      # 読み上げ1吹き出しあたりの文章数 (1〜5)
    "tts_read_strip_enabled": True,    # 読み上げ時に除去文字を適用するか
    "tts_read_strip_chars":   "()（）",  # 除去する括弧ペア文字列
    "tts_read_max_chars":     1024,    # TTS送出1回あたりの最大文字数
    # 自動応答設定
    "auto_reply_delay":   3,       # 自動応答待機秒数 (1〜30)
    "auto_reply_trigger": "audio", # "audio"=音声完了後 / "llm"=テキスト生成完了後
    "auto_reply_user_prompt": "",  # 空=デフォルトプロンプト使用
    # Speaker Embedding設定
    "prefer_speaker_embedding": True,   # True=Embeddingを優先(両方ある場合)
    "v4_include_legacy_reference": False, # v4の複数参照時に従来音声も追加する
    # 記憶・関係性設定
    "memory_enabled":         True,  # True=キャラごとにユーザーを記憶する
    "memory_update_interval": 6,     # ユーザー発言N回ごとに記憶を更新 (1〜30)
    # 会話履歴設定
    "history_max_messages":   30,    # LLMに渡す履歴の最大メッセージ数 (0=無制限)
    # アシスタントモード
    "assistant_mode":         False, # True=キャラの人格・口調のままアシスタントとして応答する
}

def load_settings() -> dict:
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            merged = {**DEFAULT_SETTINGS, **saved}
            return merged
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)

_settings_lock = threading.Lock()

def save_settings(data: dict):
    """アトミック書き込み: 一時ファイルに書いてからリネームすることで
    部分書き込みによる JSON 破損を防ぐ。"""
    dir_name = os.path.dirname(os.path.abspath(SETTINGS_FILE))
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix='.tmp', prefix='settings_')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, SETTINGS_FILE)  # プラットフォーム問わずアトミック
    except Exception:
        try: os.unlink(tmp_path)
        except OSError: pass
        raise

# --- 設定 ---
# 環境変数（起動時参照用）
_ENV_LLM_API_URL = os.getenv("LLM_API_URL", "")
_ENV_TTS_API_URL = os.getenv("TTS_API_URL", "")

# LLMサーバプリセット
LLM_PRESETS = [
    {"id": "lm-studio",      "label": "LM Studio",            "host": "localhost", "port": 1234,  "path": "/v1", "key": "lm-studio", "supports_unload": True,  "supports_load": True,  "requires_model": False},
    {"id": "lm-studio-bionic", "label": "LM Studio Bionic",      "host": "localhost", "port": 1234,  "path": "/v1", "key": "lm-studio", "supports_unload": True,  "supports_load": True,  "requires_model": False, "note": "従来の LM Studio と同時に起動している場合、ポートが 1235 などに変わることがあります。接続できないときは Bionic 側のサーバー設定でポートを確認してください。"},
    {"id": "ollama",         "label": "Ollama",                "host": "localhost", "port": 11434, "path": "/v1", "key": "ollama",    "supports_unload": True,  "supports_load": True,  "requires_model": True},
    {"id": "text-gen-webui", "label": "text-generation-webui", "host": "localhost", "port": 5000,  "path": "/v1", "key": "",          "supports_unload": True,  "supports_load": True,  "requires_model": False},
    {"id": "koboldcpp",      "label": "KoboldCpp",             "host": "localhost", "port": 5001,  "path": "/v1", "key": "",          "supports_unload": False, "supports_load": False, "requires_model": False},
    {"id": "llama-server",   "label": "llama.cpp server",      "host": "localhost", "port": 8080,  "path": "/v1", "key": "none",      "supports_unload": False, "supports_load": False, "requires_model": False},
    {"id": "strata",         "label": "Strata",                "host": "127.0.0.1", "port": 47831, "path": "/v1", "key": "",          "supports_unload": False, "supports_load": False, "requires_model": True},
    {"id": "custom",         "label": "カスタム",              "host": "",          "port": None,  "path": "/v1", "key": "",          "supports_unload": False, "supports_load": False, "requires_model": False},
]


def _localhost_as_ipv4(settings: dict) -> bool:
    """localhost を 127.0.0.1 に読み替える設定が有効か。settings に無ければ保存済みの設定を見る。"""
    flag = settings.get("localhost_as_ipv4") if isinstance(settings, dict) else None
    if flag is None:
        flag = load_settings().get("localhost_as_ipv4", True)
    return bool(flag)


def _connect_host(host, settings: dict) -> str:
    """接続に使うホスト名を返す。設定が有効なら localhost を 127.0.0.1 に読み替える。
    Windows では localhost が先にIPv6(::1)へ解決され、IPv4だけで待ち受けるサーバーへの
    接続が1回ごとに約2秒遅れることがあるため。"""
    host = str(host or "").strip() or "localhost"
    if host.lower() == "localhost" and _localhost_as_ipv4(settings):
        return "127.0.0.1"
    return host


def _connect_url(url: str, settings: dict) -> str:
    """URL のホストが localhost なら、設定に応じて 127.0.0.1 に読み替える（環境変数で指定したURL用）。"""
    try:
        parts = urllib.parse.urlsplit(url)
        if (parts.hostname or "").lower() != "localhost" or not _localhost_as_ipv4(settings):
            return url
        userinfo, at, host_port = parts.netloc.rpartition("@")
        return urllib.parse.urlunsplit(parts._replace(netloc=f"{userinfo}{at}127.0.0.1{host_port[len('localhost'):]}"))
    except ValueError:
        return url


def _build_llm_url(settings: dict) -> str:
    """設定からLLM API URLを構築する。llm_use_env=True かつ env var があれば環境変数を優先。"""
    if settings.get("llm_use_env") and _ENV_LLM_API_URL:
        return _connect_url(_ENV_LLM_API_URL, settings)
    host = _connect_host(settings.get("llm_host"), settings)
    port = settings.get("llm_port") or 1234
    path = (settings.get("llm_path") or "/v1").strip()
    if not path.startswith("/"):
        path = "/" + path
    return f"http://{host}:{port}{path}"


def _build_tts_url(settings: dict) -> str:
    """設定からTTS API URLを構築する。tts_use_env=True かつ env var があれば環境変数を優先。"""
    if settings.get("tts_use_env") and _ENV_TTS_API_URL:
        return _connect_url(_ENV_TTS_API_URL, settings)
    host = _connect_host(settings.get("tts_host"), settings)
    port = settings.get("tts_port") or 7860
    return f"http://{host}:{port}/"


def _build_vd_url(settings: dict) -> str:
    """設定から VoiceDesign 用 Gradio アプリの URL を構築する。"""
    host = _connect_host(settings.get("vd_host"), settings)
    port = settings.get("vd_port") or 7861
    return f"http://{host}:{port}/"


# ── 起動時に設定ファイルから接続情報を読み込む ──────────────────────────────
_startup_settings = load_settings()
LLM_API_URL = _build_llm_url(_startup_settings)
LLM_API_KEY = (_startup_settings.get("llm_api_key") or "lm-studio")
LLM_MODEL   = (_startup_settings.get("llm_model") or "")
TTS_API_URL = _build_tts_url(_startup_settings)
VD_API_URL  = _build_vd_url(_startup_settings)

# その他の設定
CHAR_DIR_ENV     = os.getenv("CHAR_DIR")                               # None = 未設定
CHAR_DIR         = CHAR_DIR_ENV if CHAR_DIR_ENV else "characters"
DEFAULT_CHAR_DIR = "characters"                                         # デフォルトフォルダ
BASE_PROMPT_FILE = os.path.join(PROMPTS_DIR, "base_system_prompt.txt")
ASSISTANT_PROMPT_FILE = "assistant_system_prompt.txt"                   # アシスタントモード用 (prompts/ 内)
ASMR_PROMPT_FILE      = os.path.join("acting", "asmr.txt")                  # ASMRモード用 (prompts/ 内)
MAX_HISTORY     = 10
WINDOW_WIDTH    = 300


# ── TTS詳細設定 (tts_config.json から読み込み) ────────────────────────────
# v2 デフォルト設定
_DEFAULT_TTS_V2 = {
    "checkpoint_v2":          "Aratako/Irodori-TTS-500M-v2",
    "model_device":           "cuda",
    "model_precision":        "fp32",
    "codec_device":           "cuda",
    "codec_precision":        "fp32",
    "num_steps":              20,
    "num_candidates":         1,
    "seed_raw":               "",
    "cfg_guidance_mode":      "independent",
    "cfg_scale_text":         3,
    "cfg_scale_speaker":      5,
    "cfg_scale_raw":          "",
    "context_kv_cache":       True,
    "speaker_kv_scale_raw":   "",
    "speaker_kv_min_t_raw":   "0.9",
    "speaker_kv_max_layers_raw": "",
    "cfg_min_t":              0.5,
    "cfg_max_t":              1,
    "truncation_factor_raw":  "",
    "rescale_k_raw":          "",
    "rescale_sigma_raw":      "",
}

# v3 デフォルト設定
_DEFAULT_TTS_V3 = {
    "checkpoint_v3":          "Aratako/Irodori-TTS-500M-v3",
    "model_device":           "cuda",
    "model_precision":        "fp32",
    "codec_device":           "cuda",
    "codec_precision":        "fp32",
    "num_steps":              20,
    "num_candidates":         1,
    "seed_raw":               "",
    "cfg_guidance_mode":      "independent",
    "cfg_scale_text":         3,
    "cfg_scale_speaker":      5,
    "cfg_scale_raw":          "",
    "context_kv_cache":       True,
    "speaker_kv_scale_raw":   "",
    "speaker_kv_min_t_raw":   "0.9",
    "speaker_kv_max_layers_raw": "",
    "t_schedule_mode":        "sway",
    "sway_coeff":             0.0,
}

_DEFAULT_TTS_V4 = {
    # Empty checkpoint preserves the server default. Blank steps can opt into model defaults.
    "checkpoint_v4": "",
    "num_steps": 20,
    "num_candidates": 1,
    "seed_raw": "",
    "seconds_raw": "",
    "duration_scale": 1.0,
}

_DEFAULT_TTS_V5 = {
    # 空文字は「送らない＝サーバー既定」。checkpoint が空ならサーバーの既定モデルを使う
    "checkpoint_v5":     "",
    "num_steps":         "",
    "seed_raw":          "",
    "duration_scale":    1.0,
    "t_schedule_mode":   "linear",
    "sway_coeff":        -1.0,
    "cfg_scale_text":    "",
    "cfg_scale_tag":     "",
    "cfg_scale_speaker": "",
    "cfg_scale_style":   "",
    "style_caption":     "",
}

DEFAULT_TTS_CONFIG = {"v2": _DEFAULT_TTS_V2, "v3": _DEFAULT_TTS_V3, "v4": _DEFAULT_TTS_V4, "v5": _DEFAULT_TTS_V5}

def load_tts_config() -> dict:
    """tts_config.json を読み込む。なければデフォルトを書き出して返す。
    旧形式（平坦な辞書）は自動マイグレーションしてバージョン別構造に変換する。"""
    if os.path.exists(TTS_CONFIG_FILE):
        try:
            with open(TTS_CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            # 旧形式マイグレーション: トップレベルに "v2"/"v3" キーがなければ旧形式
            if not any(version in saved for version in DEFAULT_TTS_CONFIG):
                print("[TTS Config] 旧形式を検出: バージョン別構造にマイグレーションします")
                old_flat = saved
                migrated = {
                    "v2": {**_DEFAULT_TTS_V2,
                           **{k: v for k, v in old_flat.items() if k in _DEFAULT_TTS_V2}},
                    "v3": {**_DEFAULT_TTS_V3,
                           **{k: v for k, v in old_flat.items() if k in _DEFAULT_TTS_V3}},
                    "v4": dict(_DEFAULT_TTS_V4),
                    "v5": dict(_DEFAULT_TTS_V5),
                }
                if "checkpoint_v2" in old_flat:
                    migrated["v2"]["checkpoint_v2"] = old_flat["checkpoint_v2"]
                if "checkpoint_v3" in old_flat:
                    migrated["v3"]["checkpoint_v3"] = old_flat["checkpoint_v3"]
                save_tts_config(migrated)
                return migrated
            # 新形式: 各バージョンをデフォルトで補完
            return {version: {**defaults, **saved.get(version, {})}
                    for version, defaults in DEFAULT_TTS_CONFIG.items()}
        except Exception as e:
            print(f"[TTS Config] Failed to load {TTS_CONFIG_FILE}: {e}")
    save_tts_config(DEFAULT_TTS_CONFIG)
    return {version: dict(defaults) for version, defaults in DEFAULT_TTS_CONFIG.items()}

def save_tts_config(data: dict):
    with open(TTS_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[TTS Config] Saved to {TTS_CONFIG_FILE}")

# 起動時に読み込み（グローバル変数として保持）
TTS_CONFIG: dict = load_tts_config()

# バージョン別に /_run_generation へ送るパラメータキーセット
_TTS_V2_SEND_KEYS = frozenset({
    "model_device", "model_precision", "codec_device", "codec_precision",
    "num_steps", "num_candidates", "seed_raw",
    "cfg_guidance_mode", "cfg_scale_text", "cfg_scale_speaker", "cfg_scale_raw",
    "cfg_min_t", "cfg_max_t",
    "context_kv_cache",
    "truncation_factor_raw", "rescale_k_raw", "rescale_sigma_raw",
    "speaker_kv_scale_raw", "speaker_kv_min_t_raw", "speaker_kv_max_layers_raw",
})
_TTS_V3_SEND_KEYS = frozenset({
    "model_device", "model_precision", "codec_device", "codec_precision",
    "num_steps", "num_candidates", "seed_raw",
    "cfg_guidance_mode", "cfg_scale_text", "cfg_scale_speaker", "cfg_scale_raw",
    "t_schedule_mode", "sway_coeff",
    "context_kv_cache",
    "speaker_kv_scale_raw", "speaker_kv_min_t_raw", "speaker_kv_max_layers_raw",
})
_TTS_V4_SEND_KEYS = _TTS_V2_SEND_KEYS | _TTS_V3_SEND_KEYS | {
    "seconds_raw", "duration_scale", "lora_adapter_raw",
}


# --- OpenAI クライアント ---
client = OpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY)


# 音声管理辞書
# { "req_id": {"audios": [b64,...], "queued": N, "completed": N} }
# queued == completed になったとき「全音声が届いた」と判定できる
finished_audios: dict = {}
finished_audios_lock = threading.Lock()

# --- TTS キュー ---
generate_queue: queue.Queue = queue.Queue()
error_queue = queue.Queue()
tts_generate_lock = threading.Lock()  # tts_client はスレッドセーフでないため排他制御
voice_source_lock = threading.Lock()


# --- 共通クライアントの保持 ---
tts_client = None
tts_api_version: str = "v2"      # get_tts_client() 接続時に設定・検出（v2/v3/v4/v5）
tts_supports_embedding: bool = False  # 接続先APIがSpeaker Embeddingに対応するか


# v5 の Gradio 入力。値はラベル（接続時に parameter_name へ引き直す）
_V5_LABELS = {
    "checkpoint":        "Checkpoint",
    "text":              "Text",
    "speaker_source":    "Speaker",
    "voice_caption":     "Voice caption",
    "ref_wavs":          "Reference audio",
    "ref_embed":         "Speaker Inversion embedding",
    "style_caption":     "Style caption",
    "duration_scale":    "Duration scale",
    "num_candidates":    "Candidates",
    "seed":              "Seed",
    "num_steps":         "Sampling steps",
    "cfg_scale_text":    "Text guidance",
    "cfg_scale_tag":     "Tag guidance",
    "cfg_scale_speaker": "Speaker guidance",
    "cfg_scale_voice":   "Voice caption guidance",
    "cfg_scale_style":   "Style caption guidance",
    "t_schedule_mode":   "Time schedule",
    "sway_coeff":        "Sway coefficient",
}


def _v5_params(info: dict) -> list:
    named = info.get("named_endpoints", {}) if isinstance(info, dict) else {}
    endpoint = named.get("/generate", {}) if isinstance(named, dict) else {}
    parameters = endpoint.get("parameters", []) if isinstance(endpoint, dict) else []
    return parameters if isinstance(parameters, list) else []


def _v5_param_name(params: list, key: str) -> str | None:
    label = _V5_LABELS.get(key)
    if not label:
        return None
    matches = [
        param for param in params
        if isinstance(param, dict)
        and (param.get("label") == label
             or isinstance(param.get("label"), str) and param["label"].startswith(label + " ("))
    ]
    if len(matches) != 1:
        return None
    return matches[0].get("parameter_name")


def _v5_build_kwargs(params: list, values: dict, *, required: tuple = ("text", "speaker_source")) -> dict:
    kwargs = {}
    required_names = {}
    for key in required:
        parameter_name = _v5_param_name(params, key)
        if parameter_name is None:
            label = _V5_LABELS.get(key, key)
            raise RuntimeError(f"v5 APIに入力「{label}」が見つかりません")
        required_names[key] = parameter_name

    for param in params:
        if not isinstance(param, dict) or param.get("parameter_has_default", True):
            continue
        parameter_name = param.get("parameter_name")
        if parameter_name:
            kwargs[parameter_name] = "" if param.get("component") == "Textbox" else None

    for key, value in values.items():
        label = _V5_LABELS.get(key, key)
        parameter_name = required_names.get(key) or _v5_param_name(params, key)
        if parameter_name is None:
            must_exist = key in required or (
                key in {"ref_wavs", "ref_embed", "voice_caption"} and value not in (None, "")
            )
            if must_exist:
                raise RuntimeError(f"v5 APIに入力「{label}」が見つかりません")
            print(f"[TTS] v5: 入力「{label}」がないため送信しません")
            continue
        kwargs[parameter_name] = value
    return kwargs


def _tts_profile_from_info(info: dict) -> str:
    named = info.get("named_endpoints", {}) if isinstance(info, dict) else {}
    if not isinstance(named, dict):
        return "v2"
    params = _v5_params(info)
    speaker_name = _v5_param_name(params, "speaker_source")
    speaker = next((p for p in params if p.get("parameter_name") == speaker_name), {})
    speaker_type = speaker.get("type", {}) if isinstance(speaker, dict) else {}
    speaker_enum = speaker_type.get("enum", []) if isinstance(speaker_type, dict) else []
    if "/generate" in named and "reference" in speaker_enum:
        return "v5"

    endpoint = named.get("/_run_generation", {})
    parameters = endpoint.get("parameters", []) if isinstance(endpoint, dict) else []
    param_names = [p.get("parameter_name") or p.get("label", "") for p in parameters if isinstance(p, dict)]
    if "/_run_generation" in named and _tts_reference_is_multiple(info):
        return "v4"
    return "v3" if "t_schedule_mode" in param_names else "v2"


def detect_tts_version(client) -> str:
    """Gradio APIの互換プロファイルを検出する。ロード中のモデル世代とは別。"""
    try:
        version = _tts_profile_from_info(client._info)
        print(f"[TTS] API version detected: {version}")
        return version
    except Exception as e:
        print(f"[TTS] Version detection failed, falling back to v2: {e}")
        return "v2"


def detect_speaker_embedding_support(client) -> bool:
    """接続中のTTSサーバーがSpeaker Embeddingに対応しているか検出する。"""
    try:
        info = client if isinstance(client, dict) else client._info
        if _tts_profile_from_info(info) == "v5":
            supported = _v5_param_name(_v5_params(info), "ref_embed") is not None
        else:
            named = info.get("named_endpoints", {})
            run_gen = named.get("/_run_generation", {})
            params_list = run_gen.get("parameters", []) if isinstance(run_gen, dict) else []
            param_names = [p.get("parameter_name") or p.get("label", "") for p in params_list]
            supported = "uploaded_speaker_embedding" in param_names
        print(f"[TTS] Speaker Embedding support: {supported}")
        return supported
    except Exception as e:
        print(f"[TTS] Speaker Embedding detection failed: {e}")
        return False


def _refresh_embedding_support() -> None:
    """接続先のAPI形式とSpeaker Embedding対応を再確認する。"""
    global tts_client, tts_api_version, tts_supports_embedding
    try:
        url = TTS_API_URL.rstrip('/') + '/gradio_api/info'
        req = _urllib_req.Request(url)
        with _urllib_req.urlopen(req, timeout=3) as resp:
            info = json.loads(resp.read())
        detected_version = _tts_profile_from_info(info)
        configured = load_settings().get("tts_api_version", "auto")
        new_version = configured if configured in DEFAULT_TTS_CONFIG else detected_version
        new_support = detect_speaker_embedding_support(info)
        if new_version != tts_api_version and tts_client is not None:
            tts_client = None
        tts_api_version = new_version
        tts_supports_embedding = new_support
        print(f"[TTS] API version (refreshed): {tts_api_version}")
        print(f"[TTS] Speaker Embedding support (refreshed): {tts_supports_embedding}")
    except Exception as e:
        print(f"[TTS] Embedding support refresh failed, keeping current value ({tts_supports_embedding}): {e}")


def get_tts_client():
    """Gradio Clientをシングルトンで取得。接続時にAPIバージョンとEmbedding対応を検出する。"""
    global tts_client, tts_api_version, tts_supports_embedding
    if tts_client is None:
        try:
            print(f"Connecting to TTS Server at {TTS_API_URL}...")
            tts_client = Client(TTS_API_URL)
            configured = load_settings().get("tts_api_version", "auto")
            if configured in DEFAULT_TTS_CONFIG:
                tts_api_version = configured
                print(f"[TTS] API version (manual): {tts_api_version}")
            else:
                tts_api_version = detect_tts_version(tts_client)
            tts_supports_embedding = detect_speaker_embedding_support(tts_client)
            print(f"Successfully connected to TTS Server (API: {tts_api_version}).")
        except Exception as e:
            print(f"Failed to connect to TTS Server: {e}")
    return tts_client


# --- TTS 生成ワーカー ---

def tts_generator_worker():
    """裏側で音声を生成し続けるワーカー"""
    while True:
        item = generate_queue.get()
        if item is None:
            break

        text, voice_path, embedding_path, embedding_forced, req_id = item
        try:
            audio_b64 = generate_and_encode_tts(
                text, voice_path, embedding_path, embedding_forced=embedding_forced
            )
        except Exception as e:
            print(f"Worker Error: {e}")
            audio_b64 = None
        finally:
            # 成否に関わらず completed をインクリメントし、音声があれば追加
            with finished_audios_lock:
                if req_id in finished_audios:
                    if audio_b64:
                        finished_audios[req_id]["audios"].append(audio_b64)
                        print(f"[TTS] Generated for {req_id}: {text[:20]}...")
                    else:
                        print(f"[TTS] Failed (skipped) for {req_id}: {text[:20]}...")
                    finished_audios[req_id]["completed"] += 1
            generate_queue.task_done()

# スレッドを開始
threading.Thread(target=tts_generator_worker, daemon=True).start()


# --- キャラクター読み込み ---

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"]
# zip展開キャッシュ先
ZIP_CACHE_DIR = os.path.join("characters", ".zip_cache")


def _find_image(directory: str, base: str) -> str | None:
    """directory 内で base 名に一致する画像ファイルパスを返す"""
    for ext in IMAGE_EXTS:
        p = os.path.join(directory, base + ext)
        if os.path.exists(p):
            return p
    return None


def _extract_zip(zip_path: str) -> str:
    """
    zip を ZIP_CACHE_DIR/<stem>/ に展開し、展開先ディレクトリを返す。
    既に展開済みかつ zip より新しければ再展開しない。
    """
    os.makedirs(ZIP_CACHE_DIR, exist_ok=True)
    stem = Path(zip_path).stem
    dest = os.path.join(ZIP_CACHE_DIR, stem)

    zip_mtime  = os.path.getmtime(zip_path)
    dest_mtime = os.path.getmtime(dest) if os.path.exists(dest) else 0

    if dest_mtime < zip_mtime:
        # 再展開
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.makedirs(dest, exist_ok=True)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                # Windows(7-Zip等)でCP932エンコードされたファイル名に対応
                # UTF-8フラグが立っていないエントリはCP932として再デコードする
                for info in zf.infolist():
                    if not (info.flag_bits & 0x800):  # UTF-8フラグなし
                        try:
                            info.filename = info.filename.encode('cp437').decode('cp932')
                        except (UnicodeDecodeError, UnicodeEncodeError):
                            pass  # デコード失敗時はそのまま使用
                    zf.extract(info, dest)
            print(f"[ZIP] Extracted: {zip_path} → {dest}")
        except Exception as e:
            print(f"[ZIP] Failed to extract {zip_path}: {e}")
            shutil.rmtree(dest, ignore_errors=True)
            return ""
    return dest


def _speaker_embedding_file(directory: str, target: str) -> str | None:
    """完全一致を優先し、見つからなければ大文字小文字を無視して探す。"""
    try:
        candidate = os.path.join(directory, target)
        if not os.path.exists(candidate):
            target_lower = target.lower()
            candidate = next(
                (os.path.join(directory, name) for name in os.listdir(directory)
                 if name.lower() == target_lower),
                None,
            )
        return candidate if candidate and os.path.exists(candidate) else None
    except OSError:
        return None


def _char_from_dir(base: str, directory: str) -> dict | None:
    """
    directory 内に <base>.txt があればキャラクター辞書を返す。
    txt が存在しない場合は None。
    音声は .wav を優先し、なければ .mp3 を使用する。
    """
    txt_path = os.path.join(directory, base + ".txt")
    if not os.path.exists(txt_path):
        # サブフォルダ内でフォルダ名と異なるtxtを探す
        txts = [f for f in os.listdir(directory) if f.endswith(".txt")]
        if not txts:
            return None
        txt_path = os.path.join(directory, txts[0])
        base = Path(txts[0]).stem

    wav_path = os.path.join(directory, base + ".wav")
    mp3_path = os.path.join(directory, base + ".mp3")
    has_wav  = os.path.exists(wav_path)
    has_mp3  = os.path.exists(mp3_path)

    if has_wav:
        active_voice = wav_path
    elif has_mp3:
        active_voice = mp3_path
    else:
        # 同名でなくとも .wav / .mp3 が1つだけあれば使う（.wav 優先）
        wavs = [f for f in os.listdir(directory) if f.endswith(".wav")]
        mp3s = [f for f in os.listdir(directory) if f.endswith(".mp3")]
        if wavs:
            wav_path     = os.path.join(directory, wavs[0])
            active_voice = wav_path
            has_wav      = True
            if mp3s:
                mp3_path = os.path.join(directory, mp3s[0])
                has_mp3  = True
        elif mp3s:
            mp3_path     = os.path.join(directory, mp3s[0])
            active_voice = mp3_path
            has_mp3      = True
        else:
            active_voice = None

    has_voice = active_voice is not None

    # Speaker Embedding: フラット配置では名前が一致するファイルだけを認識する。
    embedding_path = _speaker_embedding_file(directory, base + ".speaker.safetensors")
    try:
        directory_names = os.listdir(directory)
    except OSError:
        directory_names = []

    embedding_paths = {}
    for profile in ("v4", "v5"):
        other_character = f"{base}.{profile}.txt".lower()
        if any(name.lower() == other_character for name in directory_names):
            embedding_paths[profile] = None
        else:
            embedding_paths[profile] = _speaker_embedding_file(
                directory, f"{base}.{profile}.speaker.safetensors"
            )

    return {
        "name":           base if has_voice else f"{base} (音声なし)",
        "prompt":         txt_path,
        "voice_path":     active_voice,
        "mp3_path":       mp3_path if has_mp3 else None,
        "image_path":     _find_image(directory, base),
        "has_voice":      has_voice,
        "has_mp3":        has_mp3,
        "embedding_path": embedding_path,
        "embedding_paths": embedding_paths,
        "has_embedding":  embedding_path is not None or any(embedding_paths.values()),
    }


def _scan_char_dir(scan_dir: str, char_list: list, seen_names: set) -> None:
    """scan_dir 内のキャラクターを char_list に追加する。seen_names に既にある名前はスキップ。"""
    if not os.path.exists(scan_dir):
        return

    for entry in sorted(os.listdir(scan_dir)):
        full_path = os.path.join(scan_dir, entry)

        # ── パターン1: フラット (.txt) ──────────────────────────
        if entry.endswith(".txt"):
            base = Path(entry).stem
            if base in seen_names:
                continue
            char = _char_from_dir(base, scan_dir)
            if char:
                char["char_format"] = "flat"
                seen_names.add(base)
                char_list.append(char)

        # ── パターン2: サブフォルダ ──────────────────────────────
        elif os.path.isdir(full_path) and entry != ".zip_cache":
            base = entry
            if base in seen_names:
                continue
            char = _char_from_dir(base, full_path)
            if char:
                char["char_format"] = "subfolder"
                seen_names.add(base)
                char_list.append(char)

        # ── パターン3: zip ───────────────────────────────────────
        elif entry.endswith(".zip"):
            base = Path(entry).stem
            if base in seen_names:
                continue
            dest = _extract_zip(full_path)
            if not dest:
                continue
            # 展開先がフォルダ1つだけの場合はその中を見る
            sub_entries = os.listdir(dest)
            if len(sub_entries) == 1 and os.path.isdir(os.path.join(dest, sub_entries[0])):
                search_dir = os.path.join(dest, sub_entries[0])
            else:
                search_dir = dest
            char = _char_from_dir(base, search_dir)
            if not char:
                # stem名と一致しなくてもtxtを探す
                char = _char_from_dir(
                    Path([f for f in os.listdir(search_dir) if f.endswith(".txt")][0]).stem
                    if any(f.endswith(".txt") for f in os.listdir(search_dir)) else base,
                    search_dir,
                )
            if char:
                char["char_format"] = "zip"
                char["zip_path"] = full_path
                seen_names.add(base)
                char_list.append(char)


def get_dynamic_characters() -> list:
    # CHAR_DIR が存在しない場合は作成して空を返す
    if not os.path.exists(CHAR_DIR):
        os.makedirs(CHAR_DIR)
        return []

    char_list: list[dict] = []
    seen_names: set[str]  = set()   # 重複防止 (CHAR_DIR 側が優先)

    # CHAR_DIR を先にスキャン (優先度高)
    _scan_char_dir(CHAR_DIR, char_list, seen_names)

    # CHAR_DIR 環境変数が有効 かつ char_dir_also_default=True の場合は
    # デフォルトフォルダも追加でスキャン (同名はCHAR_DIR側を優先済み)
    settings = load_settings()
    if CHAR_DIR_ENV and settings.get("char_dir_also_default", False):
        if os.path.normpath(CHAR_DIR) != os.path.normpath(DEFAULT_CHAR_DIR):
            _scan_char_dir(DEFAULT_CHAR_DIR, char_list, seen_names)

    return char_list


# --- アプリ状態 ---
class AppState:
    def __init__(self):
        self.chars:          list  = []
        self.selected:       dict  = {}
        self.memory:         list  = []
        self.base_prompt:    str   = ""
        self.mem_pending:    list  = []    # 記憶抽出待ちの発言 (人間の入力とその応答のみ)
        self.mem_user_turns: int   = 0     # mem_pending 内のユーザー発言数
        self.session_ctx:    dict  = {}    # 会話開始時の状況 (前回からの経過など)
        self.asmr_mode:      bool  = False # ASMRモード（v5のみ・保存しない）

state = AppState()

# Normal chat and game mode share only this short reservation gate. The lock is
# never held across an LLM request or a streaming response.
_conversation_gate = threading.RLock()
_conversation_epoch = str(uuid.uuid4())
_normal_revision = 0
_normal_generations: dict[str, dict] = {}
_view_reset_records: dict[tuple[str, str], tuple[str, dict, float]] = {}
_game_transcript_writer = GameTranscriptWriter()


def _conversation_snapshot() -> tuple[str, int]:
    return _conversation_epoch, _normal_revision


class _GameLLMFactory:
    def snapshot(self):
        settings = load_settings()
        client = OpenAI(
            base_url=_build_llm_url(settings),
            api_key=settings.get("llm_api_key") or "lm-studio",
        )
        return OpenAIGameLLM(client, settings.get("llm_model") or "local-model")


def _save_game_transcript(session) -> str | None:
    if not load_settings().get("log_auto_save", True):
        return None
    try:
        _game_transcript_writer.save(session)
        return None
    except Exception:
        return "公開ログを自動保存できませんでした。記録はこのゲーム中のRAMに保持しています。"


def _normal_busy() -> bool:
    if _normal_generations:
        return True
    audio_lock = globals().get("finished_audios_lock")
    audio_state = globals().get("finished_audios")
    if audio_lock is not None and audio_state is not None:
        with audio_lock:
            return any(item.get("queued", 0) > item.get("completed", 0) for item in audio_state.values())
    return False


_game_save_store = GameSaveStore(Path(__file__).resolve().parent / "game_saves")
_game_engine = GameEngine(
    _GameLLMFactory(),
    gate_lock=_conversation_gate,
    normal_busy=_normal_busy,
    conversation_state=_conversation_snapshot,
    transcript_save=_save_game_transcript,
)


def _reserve_normal_generation(request: Request, *, bump_revision: bool = True) -> str:
    global _normal_revision
    page_id = request.headers.get("X-Bridge-Page-Id")
    epoch = request.headers.get("X-Conversation-Epoch")
    with _conversation_gate:
        if epoch and epoch != _conversation_epoch:
            raise HTTPException(409, detail={"code": "STALE_CONVERSATION"})
        try:
            _game_engine.guard_normal(page_id, epoch)
        except GameError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code}) from exc
        token = str(uuid.uuid4())
        _normal_generations[token] = {"page_id": page_id, "epoch": _conversation_epoch}
        if bump_revision:
            _normal_revision += 1
        return token


def _release_normal_generation(token: str):
    with _conversation_gate:
        _normal_generations.pop(token, None)


def _tracked_normal_stream(stream, token: str):
    try:
        yield from stream
    finally:
        _release_normal_generation(token)


def _conversation_transition(request: Request | None = None, *, page_id: str | None = None, epoch: str | None = None, view_reset: bool = False):
    global _conversation_epoch, _normal_revision
    page_id = page_id or (request.headers.get("X-Bridge-Page-Id") if request else None)
    epoch = epoch or (request.headers.get("X-Conversation-Epoch") if request else None)
    with _conversation_gate:
        if _normal_generations:
            raise HTTPException(409, detail={"code": "GAME_BUSY"})
        if epoch and epoch != _conversation_epoch:
            raise HTTPException(409, detail={"code": "STALE_CONVERSATION"})
        if view_reset:
            session = _game_engine.current(page_id or "")
            if session and session.status != "suspended":
                raise HTTPException(409, detail={"code": "GAME_BUSY"})
        try:
            _game_engine.transition(page_id, epoch)
        except GameError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code}) from exc
        _conversation_epoch = str(uuid.uuid4())
        _normal_revision = 0
        return {"conversation_epoch": _conversation_epoch, "normal_revision": _normal_revision}

# --- FastAPI ---
app = FastAPI(title="Bridge WebUI")


@app.exception_handler(GameError)
async def _game_error_handler(request: Request, exc: GameError):
    return JSONResponse(status_code=exc.status_code, content={"detail": {"code": exc.code}})

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 自動起動用
def open_browser():
    port = os.getenv("BRIDGE_PORT", "8001")
    url = f"http://localhost:{port}"
    time.sleep(2)
    print(f"[INFO] Opening browser at {url}")
    webbrowser.open(url)


# --- index.html 配信 ---
@app.get("/")
def root():
    return FileResponse("index.html")

# --- キャラクター一覧 ---
@app.get("/characters")
def list_characters():
    state.chars = get_dynamic_characters()
    return [{
        "index":         i,
        "character_id":  os.path.abspath(c.get("prompt", c["name"])),
        "name":          c["name"],
        "has_image":     c["image_path"] is not None,
        "has_voice":     c["has_voice"],
        "has_embedding": c.get("has_embedding", False),
    } for i, c in enumerate(state.chars)]

# --- キャラクター画像 ---
@app.get("/characters/{idx}/image")
def get_character_image(idx: int):
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404)

    img_path = state.chars[idx].get("image_path")
    if not img_path or not os.path.exists(img_path):
        raise HTTPException(404)

    with Image.open(img_path) as source:
        # Palette PNGs can carry transparency without an alpha band.
        has_alpha = "A" in source.getbands() or "transparency" in source.info
        img = source.convert("RGBA" if has_alpha else "RGB")
    img = crop_center(img)
    img = img.resize((640, 640), Image.LANCZOS)

    buf = io.BytesIO()
    if has_alpha:
        img.save(buf, format="PNG")
    else:
        img.save(buf, format="JPEG", quality=95)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png" if has_alpha else "image/jpeg")

def crop_center(img):
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = 0
    return img.crop((left, top, left + size, top + size))

# --- システムプロンプト合成ヘルパー ---

def _read_file_prompt(fname: str) -> str:
    """system_prompt_file の値からテキストを読んで返す。"""
    if not fname:
        return ""
    fpath = os.path.join(PROMPTS_DIR, fname)
    if os.path.exists(fpath):
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            pass
    return ""


def _get_active_sys_prompt_text(settings: dict) -> str:
    """設定からアクティブなシステムプロンプトテキストを返す。

    assistant_mode=True のとき: アシスタントモード用ファイルを返す（ファイル/スロットの選択より優先）
    slot_and_file=True のとき: ファイル + スロットを両方返す（改行2つで連結）
    slot_and_file=False のとき: スロットが有効ならスロットのみ、なければファイル
    """
    if settings.get("assistant_mode"):
        assistant_text = _read_file_prompt(ASSISTANT_PROMPT_FILE)
        if assistant_text:
            return assistant_text
        # ファイルが無い/空の場合は通常のシステムプロンプトで動作を続ける
        print(f"[Prompt] WARNING: {ASSISTANT_PROMPT_FILE} が見つかりません。通常のシステムプロンプトを使用します。")

    slot          = settings.get("active_user_slot", -1)
    slots         = settings.get("user_slots", ["", "", "", "", ""])
    fname         = settings.get("system_prompt_file", "")
    slot_and_file = settings.get("slot_and_file", False)

    slot_text = ""
    if isinstance(slot, int) and 0 <= slot < len(slots):
        slot_text = (slots[slot] or "").strip()

    file_text = _read_file_prompt(fname)

    if slot_and_file:
        # 同時利用: ファイル → スロットの順で連結
        parts = [t for t in [file_text, slot_text] if t]
        return "\n\n".join(parts)
    else:
        # 従来動作: スロットが有効ならスロットだけ、なければファイル
        if slot_text:
            return slot_text
        return file_text


def _acting_format(settings: dict) -> str:
    """LLM に書かせる演技指定の形式。"""
    configured = settings.get("tts_api_version", "auto")
    profile = configured if configured in DEFAULT_TTS_CONFIG else tts_api_version
    return "tags" if profile == "v5" and settings.get("acting_style", "tags") != "emoji" else "emoji"


def _asmr_available(settings: dict) -> bool:
    """ASMRモードを使える接続先（v5）か。接続はしない。"""
    configured = settings.get("tts_api_version", "auto")
    profile = configured if configured in DEFAULT_TTS_CONFIG else tts_api_version
    return profile == "v5"


def _asmr_enabled(settings: dict) -> bool:
    """ASMRモードが有効か。接続先が v5 でなくなっていたら OFF に戻す。"""
    if state.asmr_mode and not _asmr_available(settings):
        state.asmr_mode = False
    return state.asmr_mode


def _inject_acting_directions(text: str, settings: dict) -> str:
    """プロンプトの差し込み記号を選択中の演技指定節に置き換える。"""
    format_name = _acting_format(settings)
    for mode in ("chat", "assistant"):
        marker = "{{ACTING_DIRECTIONS:" + mode + "}}"
        if marker not in text:
            continue
        path = os.path.join(PROMPTS_DIR, "acting", f"{mode}_{format_name}.txt")
        if not os.path.isfile(path):
            print(f"[Prompt] WARNING: {path} が見つかりません")
            directions = ""
        else:
            with open(path, "r", encoding="utf-8") as f:
                directions = f.read().strip()
        directions = directions.replace("{{ACTING_LIST}}", acting.render_tag_list())
        text = text.replace(marker, directions)
    return text


def _rebuild_system_message(settings: dict) -> None:
    """選択中キャラクターの system メッセージだけを作り直す。"""
    if not state.selected or not state.memory or state.memory[0].get("role") != "system":
        return
    char_setting = _resolve_char_setting(state.selected)
    state.memory[0] = {"role": "system", "content": _build_system_prompt("", char_setting, settings)}


def _acting_session(asmr: bool = False) -> acting.ActingSession:
    """今の接続先に合わせた、1回の応答ぶんの演技指定の処理。
    asmr=True の呼び出し元では、ASMRモードが有効なら囁き声で生成する。"""
    get_tts_client()
    settings = load_settings()
    terminators = str(settings.get("tts_split_chars") or "") or DEFAULT_SENTENCE_TERMINATORS
    return acting.ActingSession(tts_api_version, terminators, whisper=asmr and _asmr_enabled(settings))


def _build_system_prompt(base_prompt: str, char_setting: str, settings: dict) -> str:
    """sys_prompt + char_setting を設定順で合成する。
    base_prompt 引数は後方互換のため残すが使用しない
    sys_prompt と char_setting を設定順で合成する。"""
    sys_text   = _inject_acting_directions(_get_active_sys_prompt_text(settings), settings)
    after_char = settings.get("system_prompt_after_char", False)

    parts = []
    if after_char:
        if char_setting:
            parts.append(char_setting)
        if sys_text:
            parts.append(sys_text)
    else:
        if sys_text:
            parts.append(sys_text)
        if char_setting:
            parts.append(char_setting)

    if _asmr_enabled(settings):
        asmr_text = _read_file_prompt(ASMR_PROMPT_FILE)
        if asmr_text:
            parts.append(asmr_text)

    return "\n\n".join(parts)


# ── キャラ定義のサニタイズ（wiki転載ノイズ除去） ──
_MD_LINK_RE  = re.compile(r'\[([^\]]*)\]\(\s*(?:https?|ftp)://[^)]*\)')
_BARE_URL_RE = re.compile(r'https?://[^\s)」）】>"\']+')


def _sanitize_char_prompt(text: str) -> str:
    """キャラクター定義から wiki リンク記法と URL を除去する。
    キャラ設定 sanitize_enabled=False のキャラには適用しない。"""
    text = _MD_LINK_RE.sub(r'\1', text)             # [表示文字](URL) → 表示文字 / [](URL) → 消去
    text = _BARE_URL_RE.sub('', text)               # 裸URLを除去
    text = re.sub(r'[ \t　 ]+(?=\r?\n)', '', text)     # 行末空白を除去 (全角空白・nbsp含む)
    text = re.sub(r'(?:\r?\n){3,}', '\n\n', text)   # 3連以上の改行を空行1つに
    return text.strip()


# ── キャラクター構造化プロファイル (<キャラ名>.prompt.json) ──
PROFILE_FIELDS = ("user_address", "first_person", "tone")


def _profile_json_default_path(char: dict) -> str:
    """書き込み先の .prompt.json パス（zipはzipファイル隣のサイドカー）"""
    if char.get("char_format") == "zip" and char.get("zip_path"):
        return os.path.splitext(char["zip_path"])[0] + ".prompt.json"
    return os.path.join(os.path.dirname(char["prompt"]),
                        Path(char["prompt"]).stem + ".prompt.json")


def _load_char_profile(char: dict) -> dict:
    """<キャラ名>.prompt.json を読んで dict を返す（不在・無効は {}）。
    zip はサイドカー優先、次に展開先（zip内同梱）を見る。"""
    candidates = []
    if char.get("char_format") == "zip" and char.get("zip_path"):
        candidates.append(os.path.splitext(char["zip_path"])[0] + ".prompt.json")
    candidates.append(os.path.join(os.path.dirname(char["prompt"]),
                                   Path(char["prompt"]).stem + ".prompt.json"))
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as e:
            print(f"[Profile] Failed to load {path}: {e}")
    return {}


def _save_char_profile_fields(path: str, fields: dict) -> None:
    """profile 3項目を .prompt.json に書き込む。全項目空なら profile キーを削除し、
    他に意味のあるキーが無ければファイル自体を削除する。将来キー(prompt等)は温存。"""
    data = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except Exception as e:
            print(f"[Profile] Failed to load {path}: {e}")
    profile = data.get("profile") if isinstance(data.get("profile"), dict) else {}
    for key in PROFILE_FIELDS:
        value = str(fields.get(key, "") or "").strip()
        if value:
            profile[key] = value
        else:
            profile.pop(key, None)
    if profile:
        data["profile"] = profile
        data.setdefault("version", 1)
    else:
        data.pop("profile", None)
    if any(k != "version" for k in data):
        dir_ = os.path.dirname(path) or "."
        fd, tmp_path = tempfile.mkstemp(dir=dir_, suffix=".tmp", prefix="profile_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try: os.unlink(tmp_path)
            except OSError: pass
            raise
    elif os.path.exists(path):
        try:
            os.remove(path)
        except OSError as e:
            print(f"[Profile] Failed to remove {path}: {e}")


def _profile_block(profile: dict) -> str:
    """profile から「最重要設定」ブロックを生成する（値のある行のみ）"""
    lines = []
    if profile.get("user_address"):
        lines.append(f"- ユーザーの呼び方：{profile['user_address']}")
    if profile.get("first_person"):
        lines.append(f"- 一人称：{profile['first_person']}")
    if profile.get("tone"):
        lines.append(f"- 口調：{profile['tone']}")
    if not lines:
        return ""
    return "# 最重要設定（上の記述と矛盾する場合はこちらを優先）\n" + "\n".join(lines)


def _char_prompt_source_hash(char: dict) -> str:
    """元のキャラクター定義を読み、整形元ハッシュを返す"""
    with open(char["prompt"], "r", encoding="utf-8") as f:
        text = f.read()
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _resolve_char_setting(char: dict) -> str:
    """整形済みプロンプトまたは元txtと重要設定からキャラ設定を作る"""
    data = _load_char_profile(char)
    tuned_prompt = data.get("prompt")
    if isinstance(tuned_prompt, str) and tuned_prompt:
        char_setting = tuned_prompt
    else:
        with open(char["prompt"], "r", encoding="utf-8") as f:
            char_setting = f.read().strip()
        if load_memory(char["name"]).get("sanitize_enabled", True) is not False:
            char_setting = _sanitize_char_prompt(char_setting)

    profile_block = _profile_block(data.get("profile") or {})
    if profile_block:
        char_setting = char_setting + "\n\n" + profile_block
    return char_setting


def _tuneup_status(char: dict) -> str:
    """整形済みプロンプトが元txtの内容と一致するか返す"""
    data = _load_char_profile(char)
    if "prompt" not in data:
        return "none"
    source_hash = data.get("source_hash")
    if not isinstance(source_hash, str) or not source_hash:
        return "stale"
    try:
        return "ok" if source_hash == _char_prompt_source_hash(char) else "stale"
    except Exception:
        return "stale"


def _write_char_profile_json_atomic(path: str, data: dict) -> None:
    """.prompt.json を一時ファイル経由で置き換える"""
    dir_ = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_, suffix=".tmp", prefix="profile_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


TUNEUP_TEMPLATE = """あなたはキャラクターチャット用のペルソナプロンプトを整形する専門家です。
後述の【元のキャラクター定義】を、小型のローカルLLMでも扱いやすい形に整形してください。

## 整形の要件
1. wiki記法・URL・表組み・編集リンクなどのノイズを除去する。
2. 戦闘ボイス・メニューやUI用ボイスなど、チャット会話で使わないセリフを除外する。
3. 口調は例からの推測に任せず、明示的なルールとして言語化する（一人称、相手の呼び方、語尾、テンション、特徴的な言い回し）。
4. セリフ例は会話文脈のものだけを10〜15行厳選する。可能なら2〜3組を「ユーザー: … / キャラ: …」の対話ペアにする。
5. 人物像の要約は簡潔に（目安: 全体で2,000〜2,500文字以内）。
6. 定義にない事実を創作しない。情報が見つからない項目は空文字にする。

## 出力形式
以下のJSONを、JSONコードブロック1個だけで出力してください。他の文章は書かないでください。
"prompt" の中身は「人物要約 → 口調ルール → 厳選セリフ例」の順のプレーンテキストにしてください。

{
  "version": 1,
  "profile": {
    "user_address": "キャラクターがユーザー（会話相手）を呼ぶ呼び方",
    "first_person": "一人称",
    "tone": "口調・語尾の特徴（50文字以内）"
  },
  "prompt": "整形後のペルソナ全文"
}

## 元のキャラクター定義
```"""


# ══════════════════════════════════════════════════════
#  キャラクター長期記憶 / 関係性 (memory/<キャラ名>.json)
# ══════════════════════════════════════════════════════

from datetime import datetime as _datetime

MEMORY_DIR          = "memory"
MEMORY_MAX_FACTS    = 40   # ユーザーに関する事実の上限
MEMORY_MAX_EPISODES = 20   # エピソード要約の上限
MEMORY_MAX_PROMISES = 10   # 約束の上限
SESSION_GAP_MINUTES = 30   # この分数以上空いたら新しい会話(セッション)とみなす

_memory_file_lock   = threading.Lock()   # ファイル読み書きの排他
_memory_update_lock = threading.Lock()   # LLM抽出処理の直列化
_memory_updating: set = set()            # 抽出中のキャラキー

# (親密度の下限, 段階名, 振る舞いのヒント)
RELATIONSHIP_STAGES = [
    (0,  "まだ手探り",     "相手のことをまだよく知らない。少し距離を保ち、様子をうかがいながら話す。踏み込んだ話や甘えは控えめ。"),
    (20, "打ち解けてきた", "気軽に話せるようになってきた。冗談や本音が少しずつ出る。相手の話を覚えていて時々持ち出す。"),
    (45, "気心の知れた仲", "遠慮が減り、自分の話や弱みも見せる。相手の癖や好みを踏まえてからかったり気遣ったりする。"),
    (70, "特別な相手",     "強い信頼と愛着がある。素の自分で接し、相手の機嫌や小さな変化に敏感に反応する。沈黙も気にしない。"),
]


def _memory_key(char_name: str) -> str:
    """キャラ名からメモリファイル名に使う安全なキーを作る"""
    name = (char_name or "").replace(" (音声なし)", "").strip()
    name = re.sub(r'[\\/:*?"<>|]', '_', name)
    return name or "unknown"


def _load_voice_source_characters() -> dict:
    if not os.path.exists(VOICE_SOURCE_FILE):
        return {}
    try:
        with open(VOICE_SOURCE_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        print(f"[Voice Source] 設定を読み込めません: {e}")
        return {}
    if not isinstance(payload, dict) or payload.get("version") != 1:
        return {}
    characters = payload.get("characters")
    return characters if isinstance(characters, dict) else {}


def _voice_source_mode(char_name: str, profile: str) -> str:
    if profile not in VOICE_SOURCE_PROFILES:
        return "auto"
    modes = _load_voice_source_characters().get(_memory_key(char_name))
    if not isinstance(modes, dict):
        return "auto"
    mode = modes.get(profile)
    return mode if mode in VOICE_SOURCE_MODES else "auto"


def _set_voice_source_mode(char_name: str, profile: str, mode: str) -> None:
    if profile not in VOICE_SOURCE_PROFILES or mode not in VOICE_SOURCE_MODES:
        raise ValueError("invalid voice source")
    with voice_source_lock:
        characters = _load_voice_source_characters()
        key = _memory_key(char_name)
        modes = characters.get(key)
        modes = dict(modes) if isinstance(modes, dict) else {}
        if mode == "auto":
            modes.pop(profile, None)
        else:
            modes[profile] = mode
        if modes:
            characters[key] = modes
        else:
            characters.pop(key, None)
        _vd_write_json_atomic(VOICE_SOURCE_FILE, {"version": 1, "characters": characters})


def _voice_source_mode_label(mode: str, profile: str) -> str:
    return {
        "dedicated": f"{profile}用の話者ファイル",
        "common": "共通の話者ファイル",
        "reference": "参照音声",
    }.get(mode, "自動")


def _voice_source(char: dict | None, profile: str | None = None) -> dict:
    """キャラクターとAPI形式から、実際に使う声を決める。"""
    profile = profile or tts_api_version
    has_voice = bool(char and char.get("has_voice"))
    mode = _voice_source_mode(char.get("name", ""), profile) if char else "auto"
    result = {
        "profile": profile,
        "mode": mode,
        "embedding_path": None,
        "embedding_forced": False,
        "source": "reference" if has_voice else "none",
        "warning": None,
    }
    if char is None or not tts_supports_embedding:
        return result

    common = char.get("embedding_path")
    common = common if common and os.path.isfile(common) else None
    paths = char.get("embedding_paths") or {}
    dedicated = paths.get(profile) if isinstance(paths, dict) else None
    dedicated = dedicated if dedicated and os.path.isfile(dedicated) else None
    prefer = load_settings().get("prefer_speaker_embedding", True)

    if mode == "dedicated" and dedicated:
        result["embedding_path"] = dedicated
        result["embedding_forced"] = True
    elif mode == "common" and common:
        result["embedding_path"] = common
        result["embedding_forced"] = True
    elif mode == "reference" and has_voice:
        pass
    else:
        result["embedding_path"] = dedicated or common
        if mode != "auto":
            result["warning"] = (
                f"声の指定「{_voice_source_mode_label(mode, profile)}」は今は使えないため、自動で選びます。"
            )

    embedding_path = result["embedding_path"]
    if embedding_path and (result["embedding_forced"] or prefer or not has_voice):
        result["source"] = "dedicated" if embedding_path == dedicated else "common"
    elif has_voice:
        result["source"] = "reference"
    else:
        result["source"] = "none"
    return result


def _voice_source_options(char: dict, profile: str) -> list[dict]:
    options = [{"id": "auto", "label": "自動"}]
    paths = char.get("embedding_paths") or {}
    dedicated = paths.get(profile) if isinstance(paths, dict) else None
    if profile in ("v4", "v5") and dedicated and os.path.isfile(dedicated):
        options.append({
            "id": "dedicated",
            "label": f"{profile}用の話者ファイル（{os.path.basename(dedicated)}）",
        })
    common = char.get("embedding_path")
    if common and os.path.isfile(common):
        options.append({
            "id": "common",
            "label": f"共通の話者ファイル（{os.path.basename(common)}）",
        })
    if char.get("has_voice"):
        options.append({"id": "reference", "label": "参照音声"})
    return options


def _memory_path(char_name: str) -> str:
    return os.path.join(MEMORY_DIR, _memory_key(char_name) + ".json")


def _default_memory(char_name: str) -> dict:
    return {
        "char_name":            _memory_key(char_name),
        "relationship_enabled": False,  # キャラ設定: 関係性の変化を有効にする (既定: 無効)
        "sanitize_enabled":     True,   # キャラ設定: プロンプトのサニタイズ (既定: 有効)
        "user_facts":           [],     # ユーザーに関する事実
        "episodes":             [],     # {"date": "YYYY-MM-DD", "summary": "..."}
        "promises":             [],     # 約束・次に話すこと
        "affinity":             10,     # 親密度 0〜100
        "relationship_note":    "",     # キャラ視点のユーザーへの印象
        "sessions":             0,      # 会話(セッション)回数
        "turns":                0,      # 記憶対象になったユーザー発言の累計
        "last_seen":            None,   # 最後に会話した日時 (ISO)
    }


def load_memory(char_name: str) -> dict:
    path = _memory_path(char_name)
    mem  = _default_memory(char_name)
    with _memory_file_lock:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    mem.update({k: v for k, v in saved.items() if k in mem})
            except Exception as e:
                print(f"[Memory] Failed to load {path}: {e}")
    return mem


def save_memory(char_name: str, mem: dict) -> None:
    """アトミック書き込み (save_settings と同方式)"""
    os.makedirs(MEMORY_DIR, exist_ok=True)
    path = _memory_path(char_name)
    with _memory_file_lock:
        fd, tmp_path = tempfile.mkstemp(dir=MEMORY_DIR, suffix=".tmp", prefix="mem_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(mem, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try: os.unlink(tmp_path)
            except OSError: pass
            raise


def reset_memory(char_name: str) -> dict:
    """記憶を初期状態に戻す。キャラ設定(relationship_enabled / sanitize_enabled)は保持する"""
    old = load_memory(char_name)
    mem = _default_memory(char_name)
    mem["relationship_enabled"] = bool(old.get("relationship_enabled", False))
    mem["sanitize_enabled"] = old.get("sanitize_enabled", True) is not False
    save_memory(char_name, mem)
    return mem


def set_relationship_enabled(char_name: str, enabled: bool) -> None:
    mem = load_memory(char_name)
    mem["relationship_enabled"] = bool(enabled)
    save_memory(char_name, mem)


def set_sanitize_enabled(char_name: str, enabled: bool) -> None:
    mem = load_memory(char_name)
    mem["sanitize_enabled"] = bool(enabled)
    save_memory(char_name, mem)


def relationship_stage(affinity: int) -> tuple[str, str]:
    """親密度から (段階名, 振る舞いヒント) を返す"""
    stage = RELATIONSHIP_STAGES[0]
    for s in RELATIONSHIP_STAGES:
        if affinity >= s[0]:
            stage = s
    return stage[1], stage[2]


def _time_of_day(now: _datetime) -> str:
    h = now.hour
    if 4 <= h < 7:   return "早朝"
    if 7 <= h < 11:  return "朝"
    if 11 <= h < 14: return "昼"
    if 14 <= h < 17: return "午後"
    if 17 <= h < 19: return "夕方"
    if 19 <= h < 23: return "夜"
    return "深夜"


def _format_now(now: _datetime) -> str:
    wd = "月火水木金土日"[now.weekday()]
    return f"{now.year}年{now.month}月{now.day}日({wd}) {now.hour}時{now.minute:02d}分 ({_time_of_day(now)})"


def _elapsed_text(last_seen_iso, now: _datetime) -> str:
    """前回会話からの経過を自然な日本語で返す"""
    if not last_seen_iso:
        return "初めての会話"
    try:
        last = _datetime.fromisoformat(last_seen_iso)
    except Exception:
        return ""
    delta = now - last
    mins  = int(delta.total_seconds() // 60)
    if mins < SESSION_GAP_MINUTES: return "さっきまで話していた続き"
    if mins < 180:                 return f"{mins // 60 or 1}時間ほど前にも話した"
    if delta.days < 1:             return "今日すでに一度話している"
    if delta.days == 1:            return "昨日ぶり"
    if delta.days < 7:             return f"{delta.days}日ぶり"
    if delta.days < 30:            return f"{delta.days // 7}週間ぶり"
    if delta.days < 365:           return f"{delta.days // 30}か月ぶり"
    return "1年以上ぶり"


def _build_context_block(settings: dict) -> str:
    """system プロンプト末尾に付ける「現在の状況 / 記憶 / 関係性」ブロックを組み立てる"""
    now   = _datetime.now()
    lines = ["# 現在の状況", f"- 現在の日時: {_format_now(now)}"]

    if not settings.get("memory_enabled", True) or not state.selected:
        return "\n".join(lines)

    mem     = load_memory(state.selected["name"])
    lines.append("- チャットの利用履歴は、作中で会った回数や会っていない期間を表さない。相手との関係はペルソナ設定と会話内容に従う。")

    facts    = [f for f in mem.get("user_facts", []) if f]
    episodes = mem.get("episodes", [])[-6:]
    promises = [p for p in mem.get("promises", []) if p]

    if facts or episodes or promises:
        lines.append("")
        lines.append("# ユーザーについての記憶(今の話題に関係するときだけ自然に活かす。挨拶では持ち出さない。列挙したり「覚えてるよ」と確認したりしない)")
        for f in facts:
            lines.append(f"- {f}")
        if episodes:
            lines.append("## 最近の会話で起きたこと")
            for ep in episodes:
                lines.append(f"- {ep.get('date', '')}: {ep.get('summary', '')}".rstrip())
        if promises:
            lines.append("## 約束・次に話そうと言っていたこと")
            for p in promises:
                lines.append(f"- {p}")

    if mem.get("relationship_enabled"):
        affinity    = int(mem.get("affinity", 10))
        stage, hint = relationship_stage(affinity)
        lines.append("")
        lines.append("# 関係性(【ペルソナ設定】の関係を土台に、今の距離感として反映する)")
        lines.append(f"- 今の段階: {stage} (親密度 {affinity}/100)")
        lines.append(f"- 距離感の目安: {hint}")
        if mem.get("relationship_note"):
            lines.append(f"- あなたが相手に抱いている印象: {mem['relationship_note']}")
    return "\n".join(lines)


def _begin_session(char_name: str, settings: dict, private: bool = False) -> None:
    """キャラ選択時に呼ぶ。前回からの経過を記録し、必要ならセッション数を増やす。
    private=True (プライベートモード) のときはファイルを更新しない"""
    state.session_ctx = {}
    if not settings.get("memory_enabled", True):
        return
    now     = _datetime.now()
    mem     = load_memory(char_name)
    elapsed = _elapsed_text(mem.get("last_seen"), now)
    new_session = True
    if mem.get("last_seen"):
        try:
            gap = now - _datetime.fromisoformat(mem["last_seen"])
            new_session = gap.total_seconds() >= SESSION_GAP_MINUTES * 60
        except Exception:
            pass
    if not private:
        if new_session:
            mem["sessions"] = int(mem.get("sessions", 0)) + 1
        mem["last_seen"] = now.isoformat(timespec="seconds")
        save_memory(char_name, mem)
    state.session_ctx = {"elapsed": elapsed, "new_session": new_session}


def _touch_memory_turn(char_name: str) -> None:
    """記憶対象の1往復が完了したときに呼ぶ (最終会話日時・発言数を更新)"""
    try:
        mem = load_memory(char_name)
        mem["turns"]     = int(mem.get("turns", 0)) + 1
        mem["last_seen"] = _datetime.now().isoformat(timespec="seconds")
        save_memory(char_name, mem)
    except Exception as e:
        print(f"[Memory] touch failed: {e}")


def _greeting_instruction(settings: dict) -> str:
    """会話開始時は、時間帯に合う短い挨拶だけを返す。"""
    now  = _datetime.now()
    return (f"会話開始時の挨拶をください。今は{_time_of_day(now)}です。"
            "キャラクターの口調と設定上の関係に合う、シンプルな挨拶だけを短く1文で返してください。"
            "記憶の話題、自分の近況、質問は添えず、ユーザーの次の発言を待ってください。"
            "アクセス間隔から『久しぶり』などの再会や初対面を演出しないでください。"
            "挨拶後にユーザーが空欄を送ったときに、改めて自然な話題を一つ振ってください。")


# ── LLM による記憶抽出 ──────────────────────────────────────────────

_MEMORY_EXTRACT_PROMPT = """あなたは会話ログを読み、キャラクターが相手(ユーザー)について覚えておくべきことを整理する係です。
キャラクター自身の発言や設定は記憶の対象ではありません。ユーザーについて分かったことだけを扱います。

次のJSONオブジェクトだけを出力してください。説明文やコードブロックは不要です。
{
  "new_user_facts": ["ユーザー本人に関する新しい事実(名前・呼び方・好き嫌い・仕事や学校・家族・住んでいる場所・近況など)。既知の事実と重複するものは含めない。なければ空配列"],
  "episode_summary": "今回の会話で起きたことの要約(1〜2文、日本語)。特筆すべきことがなければ空文字",
  "promises": ["約束したこと・次に話そうと言ったこと。なければ空配列"],
  "resolved_promises": ["既存の約束のうち果たされた・不要になったもの(既存の文言をそのまま)。なければ空配列"],
  "affinity_delta": 0,
  "relationship_note": "キャラクターの視点で見た、ユーザーへの今の印象(1〜2文)。前回の印象を踏まえて更新する"
}

affinity_delta は -5〜5 の整数。楽しい・心が通った・相手が自分を気遣ってくれた会話は +1〜+5、
冷たい・そっけない・不快な会話は -1〜-5、普通の雑談は 0〜+1。"""


def _extract_json(text: str) -> dict | None:
    """LLM出力からJSONオブジェクトを取り出す (コードブロック・前後の説明文に耐える)"""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _as_str_list(v) -> list[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()]


def _run_memory_update(char_name: str, transcript: list[dict]) -> None:
    """バックグラウンドスレッドで実行: transcript から記憶を抽出して保存する"""
    key = _memory_key(char_name)
    with _memory_update_lock:
        _memory_updating.add(key)
        try:
            mem         = load_memory(char_name)
            known_facts = list(mem.get("user_facts", []))
            convo = "\n".join(
                f"{'ユーザー' if m['role'] == 'user' else 'キャラクター'}: {m['content']}"
                for m in transcript if m.get("content", "").strip()
            )
            user_msg = (
                f"【キャラクター名】{key}\n"
                "【既知のユーザー情報】\n" + ("\n".join(f"- {f}" for f in known_facts) or "- (なし)") + "\n"
                "【既存の約束】\n" + ("\n".join(f"- {p}" for p in mem.get("promises", [])) or "- (なし)") + "\n"
                f"【前回までの印象】{mem.get('relationship_note') or '(なし)'}\n\n"
                f"【会話ログ】\n{convo}"
            )
            resp = _llm_create(
                model=LLM_MODEL or "local-model",
                messages=[
                    {"role": "system", "content": _MEMORY_EXTRACT_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                stream=False,
            )
            raw  = (resp.choices[0].message.content or "").strip()
            data = _extract_json(raw)
            if data is None:
                print(f"[Memory] JSON parse failed for {key}: {raw[:120]!r}")
                return

            # 事実 (重複除去・上限)
            new_facts = _as_str_list(data.get("new_user_facts"))
            facts = known_facts
            for f in new_facts:
                if f not in facts:
                    facts.append(f)
            mem["user_facts"] = facts[-MEMORY_MAX_FACTS:]

            # エピソード
            summary = str(data.get("episode_summary") or "").strip()
            if summary:
                today = _datetime.now().strftime("%Y-%m-%d")
                mem.setdefault("episodes", []).append({"date": today, "summary": summary})
                mem["episodes"] = mem["episodes"][-MEMORY_MAX_EPISODES:]

            # 約束
            resolved = set(_as_str_list(data.get("resolved_promises")))
            promises = [p for p in mem.get("promises", []) if p not in resolved]
            for p in _as_str_list(data.get("promises")):
                if p not in promises:
                    promises.append(p)
            mem["promises"] = promises[-MEMORY_MAX_PROMISES:]

            # 親密度・印象 (キャラ設定で関係性の変化が有効なときのみ)
            delta = 0
            if mem.get("relationship_enabled"):
                try:
                    delta = int(data.get("affinity_delta", 0))
                except (TypeError, ValueError):
                    delta = 0
                delta = max(-5, min(5, delta))
                mem["affinity"] = max(0, min(100, int(mem.get("affinity", 10)) + delta))
                note = str(data.get("relationship_note") or "").strip()
                if note:
                    mem["relationship_note"] = note[:200]

            save_memory(char_name, mem)
            print(f"[Memory] Updated {key}: +{len(new_facts)} facts, affinity {delta:+d} -> {mem['affinity']}")
        except Exception as e:
            print(f"[Memory] Update failed for {key}: {e}")
        finally:
            _memory_updating.discard(key)


def _schedule_memory_update(char_name: str | None = None) -> bool:
    """mem_pending を取り出してバックグラウンドで記憶更新を開始する。開始したら True"""
    name = char_name or (state.selected.get("name") if state.selected else None)
    transcript = list(state.mem_pending)
    state.mem_pending    = []
    state.mem_user_turns = 0
    if not name or not transcript:
        return False
    threading.Thread(target=_run_memory_update, args=(name, transcript), daemon=True).start()
    return True


def _record_memory_turn(user_text: str, assistant_text: str, settings: dict) -> None:
    """記憶対象の1往復を mem_pending に積み、間隔に達したら抽出を開始する"""
    if not settings.get("memory_enabled", True) or not state.selected:
        return
    if not user_text.strip() or not assistant_text.strip():
        return
    state.mem_pending.append({"role": "user",      "content": user_text})
    state.mem_pending.append({"role": "assistant", "content": assistant_text})
    state.mem_user_turns += 1
    _touch_memory_turn(state.selected["name"])
    try:
        interval = max(1, min(30, int(settings.get("memory_update_interval", 6))))
    except (TypeError, ValueError):
        interval = 6
    if state.mem_user_turns >= interval:
        _schedule_memory_update()


def _build_llm_messages(settings: dict) -> list[dict]:
    """LLMへ渡すメッセージ列を組み立てる。
    system = 保持中のシステムプロンプト + 現在の状況/記憶/関係性ブロック
    履歴  = history_max_messages で直近に絞る (0=無制限)"""
    if not state.memory:
        return []
    has_sys     = state.memory[0].get("role") == "system"
    sys_content = state.memory[0]["content"] if has_sys else ""
    history     = state.memory[1:] if has_sys else list(state.memory)

    ctx = _build_context_block(settings)
    if ctx:
        sys_content = (sys_content + "\n\n" + ctx).strip()

    try:
        max_msgs = int(settings.get("history_max_messages", 30))
    except (TypeError, ValueError):
        max_msgs = 30
    if max_msgs > 0 and len(history) > max_msgs:
        history = history[-max_msgs:]

    if history and history[-1].get("role") == "user" and not history[-1].get("content", "").strip():
        sys_content += ("\n\n# 今回の空欄送信への応答\n"
                        "挨拶の直後なら、挨拶を繰り返さずキャラクターから自然な話題を一つ振る。"
                        "会話の途中なら直前の話の続きを話すか、話し切っていれば別の話題へ移る。"
                        "記憶を必ず使う必要はない。今の流れに合うときだけ使い、返事を催促しない。")

    return [{"role": "system", "content": sys_content}] + history


# --- キャラクター選択 ---
class SelectRequest(BaseModel):
    index: int
    private: bool = False   # True=プライベートモード (記憶ファイルを更新しない)

@app.post("/select")
def select_character(req: SelectRequest, request: Request):
    state.chars = get_dynamic_characters()
    if req.index < 0 or req.index >= len(state.chars):
        raise HTTPException(400, "Invalid index")

    prev_name = state.selected.get("name") if state.selected else None
    selected = state.chars[req.index]

    base_prompt = ""
    if os.path.exists(BASE_PROMPT_FILE):
        with open(BASE_PROMPT_FILE, "r", encoding="utf-8") as f:
            base_prompt = f.read().strip()

    char_setting = _resolve_char_setting(selected)

    settings = load_settings()
    # キャラ選択のたびにEmbedding対応とAPI形式を再確認してからプロンプトを作る。
    _refresh_embedding_support()

    # システムプロンプトの合成
    sys_prompt_text = _build_system_prompt(base_prompt, char_setting, settings)

    conversation = _conversation_transition(request)
    state.selected = selected

    state.memory = [{"role": "system", "content": sys_prompt_text}]

    # 前のキャラの未反映の会話を記憶に書き出し、新しいキャラのセッションを開始する
    if prev_name:
        _schedule_memory_update(prev_name)
    else:
        state.mem_pending    = []
        state.mem_user_turns = 0
    _begin_session(state.selected["name"], settings, private=req.private)

    # Speaker Embedding非対応APIの場合に警告メッセージを生成
    embedding_warning = None
    if state.selected.get("has_embedding") and not tts_supports_embedding:
        if state.selected.get("has_voice"):
            embedding_warning = "APIがSpeaker Embedding非対応です。リファレンスオーディオを使用します。"
        elif settings.get("no_voice_mode") == "default_voice":
            embedding_warning = "APIがSpeaker Embedding非対応です。標準音声を使用します。"
        else:
            embedding_warning = "APIがSpeaker Embedding非対応です。"
    else:
        embedding_warning = _voice_source(state.selected)["warning"]

    return {"status": "ok", "name": state.selected["name"], "embedding_warning": embedding_warning, **conversation}


@app.post("/update_system_prompt")
def update_system_prompt(request: Request):
    """システムプロンプトを再構築し、会話履歴をリセットする。
    LLMへ渡す履歴は system メッセージのみになるため文脈の汚染を防ぐ。
    UI側のログ表示はフロントエンドが保持するため見た目は変化しない。"""
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")

    char_setting = _resolve_char_setting(state.selected)

    settings = load_settings()
    sys_prompt_text = _build_system_prompt("", char_setting, settings)

    conversation = _conversation_transition(request)

    # 会話履歴をリセット。ただし最後のキャラ発言は保持して
    # 自動応答が直後にトリガーされても /user_reply_gen が機能するようにする。
    last_assistant = next(
        (m for m in reversed(list(state.memory)) if m.get("role") == "assistant"), None
    )
    state.memory = [{"role": "system", "content": sys_prompt_text}]
    if last_assistant:
        state.memory.append(last_assistant)

    return {"status": "ok", **conversation}


class AssistantModeRequest(BaseModel):
    enabled: bool


@app.post("/assistant_mode")
def set_assistant_mode(req: AssistantModeRequest):
    """アシスタントモードを切り替えて設定に保存する。
    キャラクター選択中なら system メッセージだけを差し替え、会話履歴は保持する
    （会話の途中で切り替えても文脈を引き継ぐため、/update_system_prompt と違いリセットしない）。"""
    enabled = bool(req.enabled)
    with _settings_lock:
        settings = load_settings()
        settings["assistant_mode"] = enabled
        save_settings(settings)

    _rebuild_system_message(settings)

    prompt_missing = enabled and not _read_file_prompt(ASSISTANT_PROMPT_FILE)
    return {"status": "ok", "enabled": enabled, "prompt_missing": prompt_missing}


class AsmrModeRequest(BaseModel):
    enabled: bool


@app.get("/asmr_mode")
def get_asmr_mode():
    """ASMRモードの状態と、今の接続先で使えるかを返す（TTS サーバーには接続しない）。"""
    settings = load_settings()
    return {"enabled": _asmr_enabled(settings), "available": _asmr_available(settings)}


@app.post("/asmr_mode")
def set_asmr_mode(req: AsmrModeRequest):
    """ASMRモードを切り替える。設定には保存しない（アプリを起動し直すと OFF）。
    キャラクター選択中なら system メッセージだけを差し替え、会話履歴は保持する。"""
    settings = load_settings()
    enabled = bool(req.enabled)
    if enabled and not _asmr_available(settings):
        raise HTTPException(400, "ASMRモードは Irodori-TTS v5 の接続先でだけ使えます")
    state.asmr_mode = enabled
    _rebuild_system_message(settings)
    prompt_missing = enabled and not _read_file_prompt(ASMR_PROMPT_FILE)
    return {"status": "ok", "enabled": enabled, "prompt_missing": prompt_missing}


@app.get("/status")
async def get_status():
    is_processing = not generate_queue.empty()
    return {"is_generating": is_processing}


# --- チャット ---
class ChatRequest(BaseModel):
    message: str
    tts_enabled: bool = True
    memorize: bool = True   # False=自動応答・シナリオ・プライベートモード (記憶に反映しない)


# --- 補助関数 ---
def _handle_file_with_retry(file_path: str, label: str):
    """handle_file を最大2回試行して結果を返す。失敗時は None。"""
    for attempt in range(2):
        try:
            result_hf = handle_file(file_path)
            print(f"[TTS] handle_file({label}) attempt {attempt + 1}: type={type(result_hf).__name__} value={result_hf!r}")
            if result_hf is not None and result_hf != "" and result_hf != {}:
                return result_hf
            print(f"[TTS] WARNING: handle_file({label}) が空値を返しました (attempt {attempt + 1}): {result_hf!r}")
        except Exception as hf_err:
            print(f"[TTS] handle_file({label}) attempt {attempt + 1} failed: {hf_err}")
    return None


def _tts_reference_is_multiple(client) -> bool:
    """Inspect only the reference input's schema, independently of model generation."""
    info = client if isinstance(client, dict) else getattr(client, "_info", {})
    if not isinstance(info, dict):
        return False
    named = info.get("named_endpoints", {})
    if not isinstance(named, dict):
        return False
    if "/generate" in named and "/_run_generation" not in named:
        return True
    endpoint = named.get("/_run_generation", {})
    parameters = endpoint.get("parameters", []) if isinstance(endpoint, dict) else []
    parameter = next((item for item in parameters if item.get("parameter_name") == "uploaded_audio"), {})
    root = parameter.get("type", {})

    def is_array(schema, depth=0):
        if not isinstance(schema, dict) or depth > 8:
            return False
        kind = schema.get("type")
        if kind == "array" or isinstance(kind, list) and "array" in kind:
            return True
        reference = schema.get("$ref", "")
        if isinstance(reference, str) and reference.startswith("#/"):
            target = root
            for part in reference[2:].split("/"):
                target = target.get(part.replace("~1", "/").replace("~0", "~"), {}) if isinstance(target, dict) else {}
            if is_array(target, depth + 1):
                return True
        return any(is_array(item, depth + 1) for key in ("anyOf", "oneOf") for item in schema.get(key, []))

    return is_array(root)


def _character_voice_reference(character: dict):
    """Capture references for this character, keeping its legacy file first."""
    primary = character.get("voice_path")
    if not primary or character.get("char_format") not in {"subfolder", "zip"}:
        return primary
    directory = Path(character["prompt"]).parent
    paths = [primary]
    paths.extend(str(path) for path in sorted(directory.iterdir(), key=lambda p: (p.name.casefold(), p.name))
                 if path.is_file() and path.suffix.lower() == ".wav" and path != Path(primary))
    return paths


def _tts_reference_paths(voice_path, *, multiple: bool) -> list[str]:
    # Queued audio and saved games carry their own captured list; never consult
    # state.selected here. Old saves and flat characters still pass one string.
    paths = list(voice_path) if isinstance(voice_path, (list, tuple)) else [voice_path]
    return paths if multiple else paths[:1]


def generate_and_encode_tts(text, voice_path, embedding_path=None, seed_override=None, embedding_forced=False):
    """TTSを生成してBase64文字列で返す。
    embedding_path が指定されAPIが対応している場合はSpeaker Embeddingを使用する。
    tts_client はスレッドセーフでないため tts_generate_lock で排他制御する。"""
    tts = get_tts_client()
    if tts is None:
        return None

    with tts_generate_lock:
        try:
            settings = load_settings()
            ver_key = tts_api_version if tts_api_version in DEFAULT_TTS_CONFIG else "v2"
            prefer_embedding = settings.get("prefer_speaker_embedding", True)
            use_embedding = (
                tts_supports_embedding
                and embedding_path is not None
                and (prefer_embedding or voice_path is None or embedding_forced)
            )
            if ver_key == "v5":
                ver_cfg = TTS_CONFIG.get("v5", {})
                uploaded_embedding = None
                if use_embedding:
                    if not os.path.exists(embedding_path):
                        print(f"[TTS] WARNING: embedding_path が見つかりません: {embedding_path}")
                        use_embedding = False
                    else:
                        uploaded_embedding = _handle_file_with_retry(embedding_path, "embedding")
                        if uploaded_embedding is None:
                            print(f"[TTS] WARNING: Embedding読み込み失敗。音声ファイルにフォールバック: {embedding_path}")
                            use_embedding = False

                uploaded_references = []
                if not use_embedding and voice_path:
                    multiple_references = _tts_reference_is_multiple(tts)
                    reference_paths = _tts_reference_paths(voice_path, multiple=multiple_references)
                    if multiple_references and len(reference_paths) > 1 and not settings.get("v4_include_legacy_reference", False):
                        reference_paths = reference_paths[1:]
                    for reference_path in reference_paths:
                        if not os.path.isfile(reference_path):
                            print(f"[TTS] WARNING: リファレンス音声が見つかりません: {reference_path}")
                            continue
                        reference = _handle_file_with_retry(reference_path, "audio")
                        if reference is None:
                            print(f"[TTS] WARNING: リファレンス音声の読み込みに失敗。スキップします: {reference_path}")
                        else:
                            uploaded_references.append(reference)

                values = {
                    "text": text,
                    "speaker_source": "embedding" if use_embedding else "reference" if uploaded_references else "none",
                    "ref_wavs": None if use_embedding else uploaded_references if uploaded_references else None,
                    "ref_embed": uploaded_embedding if use_embedding else None,
                    "num_candidates": 1,
                    "style_caption": ver_cfg.get("style_caption", ""),
                }
                checkpoint = ver_cfg.get("checkpoint_v5")
                if checkpoint not in (None, ""):
                    values["checkpoint"] = checkpoint
                steps = ver_cfg.get("num_steps")
                if steps not in (None, ""):
                    values["num_steps"] = str(steps)
                if seed_override is not None:
                    values["seed"] = str(seed_override)
                elif ver_cfg.get("seed_raw") not in (None, ""):
                    values["seed"] = str(ver_cfg["seed_raw"])
                for key in ("duration_scale", "t_schedule_mode", "sway_coeff"):
                    value = ver_cfg.get(key)
                    if value not in (None, ""):
                        values[key] = value
                for key in ("cfg_scale_text", "cfg_scale_tag", "cfg_scale_speaker", "cfg_scale_style"):
                    value = ver_cfg.get(key)
                    if value not in (None, ""):
                        values[key] = float(value)
                predict_kwargs = _v5_build_kwargs(_v5_params(tts._info), values)
                result = tts.predict(**predict_kwargs, api_name="/generate")
            else:
                # Embeddingを使うか判定: API対応 かつ Embeddingあり かつ (優先設定ON または 音声なし)
                print(f"[TTS] generate start: use_embedding={use_embedding} voice_path={voice_path!r} text={text[:20]!r}")
                send_keys = {"v2": _TTS_V2_SEND_KEYS, "v3": _TTS_V3_SEND_KEYS, "v4": _TTS_V4_SEND_KEYS}[ver_key]
                ver_cfg   = TTS_CONFIG.get(ver_key, {})
                filtered_config = {k: v for k, v in ver_cfg.items() if k in send_keys}
                checkpoint = ver_cfg.get(f"checkpoint_{ver_key}", "")
                if ver_key != "v4" or checkpoint:
                    filtered_config["checkpoint"] = checkpoint
                if ver_key == "v4":
                    # Textbox steps accept blank for model-specific defaults, including MF.
                    steps = filtered_config.get("num_steps", "")
                    filtered_config["num_steps"] = "" if steps is None else str(steps)
                    endpoint = tts._info.get("named_endpoints", {}).get("/_run_generation", {})
                    supported = {p.get("parameter_name") for p in endpoint.get("parameters", [])}
                    filtered_config = {k: v for k, v in filtered_config.items() if k in supported}

                uploaded_audio = None
                uploaded_embedding = None

                if use_embedding:
                    if not os.path.exists(embedding_path):
                        print(f"[TTS] WARNING: embedding_path が見つかりません: {embedding_path}")
                        use_embedding = False
                    else:
                        uploaded_embedding = _handle_file_with_retry(embedding_path, "embedding")
                        if uploaded_embedding is None:
                            print(f"[TTS] WARNING: Embedding読み込み失敗。音声ファイルにフォールバック: {embedding_path}")
                            use_embedding = False

                multiple_references = _tts_reference_is_multiple(tts)
                uploaded_references = []
                if not use_embedding and voice_path:
                    reference_paths = _tts_reference_paths(voice_path, multiple=multiple_references)
                    if multiple_references and len(reference_paths) > 1 and not settings.get("v4_include_legacy_reference", False):
                        reference_paths = reference_paths[1:]
                    for reference_path in reference_paths:
                        if not os.path.isfile(reference_path):
                            print(f"[TTS] WARNING: リファレンス音声が見つかりません: {reference_path}")
                            continue
                        reference = _handle_file_with_retry(reference_path, "audio")
                        if reference is None:
                            print(f"[TTS] WARNING: リファレンス音声の読み込みに失敗。スキップします: {reference_path}")
                        else:
                            uploaded_references.append(reference)

                uploaded_audio = uploaded_references if multiple_references else next(iter(uploaded_references), None)
                predict_kwargs = {**filtered_config, "text": text, "api_name": "/_run_generation",
                                  "uploaded_audio": uploaded_audio}
                if tts_supports_embedding:
                    predict_kwargs["uploaded_speaker_embedding"] = uploaded_embedding
                if seed_override is not None:
                    # 声づくりの会話テスト用。聞き比べのためseedだけ固定する（通常の会話では使わない）
                    predict_kwargs["seed_raw"] = str(seed_override)
                result = tts.predict(**predict_kwargs)

            res_data = result[0]
            gen_path = res_data["value"] if isinstance(res_data, dict) and "value" in res_data else res_data

            if gen_path and os.path.exists(gen_path):
                with open(gen_path, "rb") as f:
                    encoded = base64.b64encode(f.read()).decode('utf-8')
                try:
                    os.unlink(gen_path)
                except OSError:
                    pass
                return encoded
        except Exception as e:
            print(f"TTS Error: {e}")
    return None


def enqueue_tts(sentence: str, voice_path: str | list[str] | None, req_id: str,
                embedding_path=None, embedding_forced=False):
    """キューに積む前に queued カウンターをインクリメントする（必ずペアで使う）"""
    with finished_audios_lock:
        if req_id in finished_audios:
            finished_audios[req_id]["queued"] += 1
    generate_queue.put((sentence, voice_path, embedding_path, embedding_forced, req_id))


# U+FE0F(異体字セレクタ: ⏸️等) / U+200D(ZWJ: 😮‍💨等) を含めて結合絵文字を1かたまりで扱う
EMOJI_PAT = re.compile(
    r'[\U0001F300-\U0001F9FF\U00002600-\U000027BF\U0001FA00-\U0001FFFF\U00002300-\U000023FF\uFE0F\u200D]+'
)

# 文末とみなす文字の既定値。設定 tts_split_chars で変更できる。
# ♪♫☆★ は「〜ですよ♪」のように句点なしで文を終える口調への対応。
# 「～」「…」は文中にも頻出し誤分割しやすいため既定に含めない。
DEFAULT_SENTENCE_TERMINATORS = "。！？?!♪♫☆★"
_SENT_MATCHER_CACHE: dict = {}


def get_sentence_matcher(settings: dict, tag_aware: bool = False):
    """文末と、その直後の絵文字または v5 の閉じタグを含む文パターンを返す。"""
    chars = str(settings.get("tts_split_chars") or "") or DEFAULT_SENTENCE_TERMINATORS
    key = (chars, bool(tag_aware))
    pat = _SENT_MATCHER_CACHE.get(key)
    if pat is None:
        cls = "".join(re.escape(c) for c in chars)
        close_tags = ""
        if tag_aware:
            scope_names = "|".join(re.escape(name) for name in acting.SCOPED_TAGS)
            close_tags = r"(?:</(?:" + scope_names + r")>)*"
        pat = re.compile(r".*?[" + cls + r"](?:\s*" + EMOJI_PAT.pattern + r")*" + close_tags, re.S)
        _SENT_MATCHER_CACHE[key] = pat
    return pat


def split_text_sentences(text: str, settings: dict) -> list[str]:
    """完成済みテキストを文リストに分割する。v5ではタグだけの文を直前へ結合する。"""
    tag_aware = tts_api_version == "v5"
    matcher = get_sentence_matcher(settings, tag_aware=tag_aware)
    sentences: list[str] = []
    pos = 0
    for m in matcher.finditer(text):
        if m.group().strip():
            sentences.append(m.group())
        pos = m.end()
    if text[pos:].strip():
        sentences.append(text[pos:])
    if not tag_aware:
        return sentences
    merged: list[str] = []
    for sentence in sentences:
        if acting.is_tag_only_or_partial(sentence) and merged:
            merged[-1] += sentence
        else:
            merged.append(sentence)
    return merged

def clean_for_tts(text: str) -> str:
    """括弧内を除去するのみ。絵文字は元の位置のまま残す。
    irodori-TTSは文末の絵文字に反応するため、位置を変えずそのまま渡す。"""
    s = re.sub(r'[\(（].*?[\)）]', '', text)
    return s.strip()


# ── LLM呼び出しの共通処理（思考の設定・形式エラーの送り直し・思考タグの除去）──
# 思考を止める指示を受け付けなかった「URL|モデル」。以後その組み合わせでは指示を送らない
_llm_reasoning_off_rejected: set[str] = set()
_LLM_REASONING_ARG_WORDS = ("reasoning", "think", "chat_template_kwargs")
_THINK_OPEN_RE  = re.compile(r"<(?:think|thinking|reasoning|reflection)>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</(?:think|thinking|reasoning|reflection)>", re.IGNORECASE)
_THINK_TAG_MAX  = len("</reflection>")


def _is_llm_output_format_error(exc: BaseException) -> bool:
    """モデルの出力がサーバ側の解析形式に合わなかったエラーか（例: peg-gemma4）。
    出力は毎回変わるため、送り直せば通ることが多い"""
    return "does not match the expected" in str(exc).lower()


def _llm_create(*, format_retry: bool = True, **kwargs):
    """client.chat.completions.create に「LLMの思考」の設定を加えて呼ぶ。
    - 思考OFFなら思考を止める指示を送る。サーバが拒否したら外して送り直す
    - format_retry=True なら出力形式のエラーを1回だけ送り直す
    - 非ストリーミングの応答は本文から思考タグの部分を除く"""
    key = f"{LLM_API_URL}|{LLM_MODEL}"
    send_off = (load_settings().get("llm_thinking", "off") != "server"
                and key not in _llm_reasoning_off_rejected)
    while True:
        call = dict(kwargs)
        if send_off:
            call["extra_body"] = {**REASONING_OFF_BODY, **(call.get("extra_body") or {})}
        try:
            resp = client.chat.completions.create(**call)
        except Exception as e:
            if send_off and any(w in str(e).lower() for w in _LLM_REASONING_ARG_WORDS):
                print(f"[LLM] 思考を止める指示を受け付けないサーバのため、指示を外して送り直します: {e}")
                _llm_reasoning_off_rejected.add(key)
                send_off = False
                continue
            if format_retry and _is_llm_output_format_error(e):
                print(f"[LLM] 出力形式のエラーのため送り直します: {e}")
                format_retry = False
                continue
            raise
        if not call.get("stream"):
            for choice in getattr(resp, "choices", None) or []:
                msg = getattr(choice, "message", None)
                if msg is not None and msg.content:
                    msg.content = strip_reasoning(msg.content)
        return resp


class _ThinkTagFilter:
    """ストリーミングの本文から思考タグ（<think>…</think> など）の部分を取り除く。
    タグがチャンクの境目で切れても扱えるよう、タグの途中かもしれない末尾は次まで持ち越す。
    閉じタグだけを出すモデル（開きタグがテンプレート側にある）はストリーミングでは判別できないため対象外"""

    def __init__(self):
        self.pending = ""
        self.inside = False
        self.after_close = False   # 閉じタグ直後の改行・空白を落とすため

    def _emit(self, text: str, out: list) -> None:
        if self.after_close:
            text = text.lstrip()
            if not text:
                return
            self.after_close = False
        out.append(text)

    def feed(self, text: str) -> str:
        self.pending += text
        out: list[str] = []
        while True:
            m = (_THINK_CLOSE_RE if self.inside else _THINK_OPEN_RE).search(self.pending)
            if m:
                if not self.inside:
                    self._emit(self.pending[:m.start()], out)
                else:
                    self.after_close = True
                self.pending = self.pending[m.end():]
                self.inside = not self.inside
                continue
            cut = self.pending.rfind("<")
            if cut == -1 or len(self.pending) - cut >= _THINK_TAG_MAX:
                cut = len(self.pending)
            if not self.inside:
                self._emit(self.pending[:cut], out)
            self.pending = self.pending[cut:]
            return "".join(out)

    def flush(self) -> str:
        rest, self.pending = self.pending, ""
        if self.inside:
            return ""
        out: list[str] = []
        self._emit(rest, out)
        return "".join(out)


def _llm_stream_text(**kwargs):
    """ストリーミングで本文の差分を順に返す（思考タグの部分は除く）。
    本文が1文字も届く前に出力形式のエラーが起きたら、1回だけ送り直す"""
    for attempt in range(2):
        think = _ThinkTagFilter()
        sent = False
        try:
            for chunk in _llm_create(format_retry=False, stream=True, **kwargs):
                if not chunk.choices:
                    continue
                text = think.feed(chunk.choices[0].delta.content or "")
                if text:
                    sent = True
                    yield text
            tail = think.flush()
            if tail:
                yield tail
            return
        except Exception as e:
            if attempt == 0 and not sent and _is_llm_output_format_error(e):
                print(f"[LLM] 出力形式のエラーのため送り直します: {e}")
                continue
            raise


def stream_llm_with_tts(messages: list, tts_enabled: bool, memorize_user_text: str | None = None):
    req_id = f"req_{int(time.time() * 1000)}_{threading.get_ident() % 10000}"

    with finished_audios_lock:
        finished_audios[req_id] = {"audios": [], "queued": 0, "completed": 0}

    settings = load_settings()
    tts_batch_size: int = settings.get("tts_batch_size", 0)  # 0=すべて
    no_voice_mode: str  = settings.get("no_voice_mode", "off")

    voice_source = _voice_source(state.selected)
    # TTS使用可否: 音声/Embeddingありキャラ、またはデフォルト音声モードで音声なしキャラ
    tts_available = (
        state.selected.get("has_voice")
        or voice_source["embedding_path"] is not None
        or no_voice_mode == "default_voice"
    )
    # デフォルト音声モード時は voice_path=None でTTSを呼ぶ
    tts_voice_path = _character_voice_reference(state.selected) if state.selected.get("has_voice") else None
    tts_embedding_path = voice_source["embedding_path"]
    tts_embedding_forced = voice_source["embedding_forced"]
    # 演技指定の処理は TTS サーバーへの接続を伴うため、TTS を使うときだけ作る
    # （TTS オフのときに停止中のサーバーへ毎回接続を試みて応答が遅れるのを防ぐ）
    session = _acting_session(asmr=True) if tts_enabled and tts_available else None
    tag_aware = tts_api_version == "v5"
    sent_matcher = get_sentence_matcher(settings, tag_aware=tag_aware)

    full_answer = ""
    llm_buffer = ""

    # バッチ用: 確定した文のリスト
    pending_sentences: list[str] = []
    enqueued_count: int = 0  # バッチ制御カウンタ

    def flush_audios():
        with finished_audios_lock:
            audios = finished_audios[req_id]["audios"]
            while audios:
                yield f"data: {json.dumps({'audio': audios.pop(0)})}\n\n"

    def maybe_enqueue_batch():
        """pending_sentences を tts_batch_size 件ずつ結合してキューに積む。
        tts_batch_size=0 の場合はストリーム中はエンキューせず最後にまとめて送る。"""
        nonlocal pending_sentences, enqueued_count
        if tts_batch_size == 0:
            return  # 0=すべてまとめて → ストリーム中は積まない
        batch = tts_batch_size
        while len(pending_sentences) >= batch:
            chunk_sentences = pending_sentences[:batch]
            pending_sentences = pending_sentences[batch:]
            combined = "".join(chunk_sentences)
            s = clean_for_tts(combined)
            s = session.prepare(s)
            if len(s) > 1:
                enqueue_tts(s, tts_voice_path, req_id, tts_embedding_path, tts_embedding_forced)
                enqueued_count += 1

    try:
        model_name = LLM_MODEL or "local-model"
        llm_kwargs = {}
        for s_key, api_key_name in (("llm_temperature", "temperature"),
                                    ("llm_presence_penalty", "presence_penalty")):
            raw = str(settings.get(s_key, "") or "").strip()
            if raw:
                try:
                    llm_kwargs[api_key_name] = float(raw)
                except ValueError:
                    pass
        for delta in _llm_stream_text(model=model_name, messages=messages, **llm_kwargs):
            full_answer += delta
            llm_buffer += delta

            yield f"data: {json.dumps({'token': delta})}\n\n"

            if tts_enabled and tts_available:
                matches = list(sent_matcher.finditer(llm_buffer))
                if matches:
                    trailing = llm_buffer[matches[-1].end():]
                    if not trailing.strip() or (tag_aware and acting.is_tag_only_or_partial(trailing)):
                        matches.pop()
                if matches:
                    for m in matches:
                        if m.group().strip():
                            pending_sentences.append(m.group())
                    llm_buffer = llm_buffer[matches[-1].end():]
                    maybe_enqueue_batch()

            # LLM生成中に出来上がった音声はSSEでそのまま流す
            yield from flush_audios()

        # LLM終了後の残りバッファをキューへ
        if tts_enabled and tts_available:
            if llm_buffer.strip():
                pending_sentences.append(llm_buffer)
            if pending_sentences:
                if tts_batch_size == 0:
                    # 0=すべてまとめて → 全文を1リクエストで送る
                    combined = "".join(pending_sentences)
                    pending_sentences = []
                    s = clean_for_tts(combined)
                    s = session.prepare(s)
                    if len(s) > 1:
                        enqueue_tts(s, tts_voice_path, req_id, tts_embedding_path, tts_embedding_forced)
                else:
                    # 残りをバッチサイズで処理（端数は1つにまとめる）
                    while len(pending_sentences) >= tts_batch_size:
                        chunk = pending_sentences[:tts_batch_size]
                        pending_sentences = pending_sentences[tts_batch_size:]
                        combined = "".join(chunk)
                        s = clean_for_tts(combined)
                        s = session.prepare(s)
                        if len(s) > 1:
                            enqueue_tts(s, tts_voice_path, req_id, tts_embedding_path, tts_embedding_forced)
                    # 端数
                    if pending_sentences:
                        combined = "".join(pending_sentences)
                        pending_sentences = []
                        s = clean_for_tts(combined)
                        s = session.prepare(s)
                        if len(s) > 1:
                            enqueue_tts(s, tts_voice_path, req_id, tts_embedding_path, tts_embedding_forced)

        state.memory.append({"role": "assistant", "content": full_answer})
        if memorize_user_text is not None:
            _record_memory_turn(memorize_user_text, acting.strip_directions(full_answer), settings)

        # LLM完了を即通知。残音声があれば req_id をフロントに渡してポーリングさせる
        with finished_audios_lock:
            q = finished_audios[req_id]["queued"]
        has_pending = tts_enabled and tts_available and q > 0
        yield f"data: {json.dumps({'done': True, 'req_id': req_id if has_pending else None})}\n\n"

        # req_id を返した場合はポーリング側が解放するので、ここでは pop しない
        if not has_pending:
            with finished_audios_lock:
                finished_audios.pop(req_id, None)

    except Exception as e:
        import openai as _openai
        err_str = str(e)
        # エラーの種類に応じてフレンドリーメッセージを選択
        if isinstance(e, _openai.APIConnectionError):
            friendly = "LLMサーバが動いてないみたい"
        elif isinstance(e, _openai.APIStatusError):
            body = err_str.lower()
            if "model" in body or e.status_code in (503, 404):
                friendly = "モデルがロードされていないみたい"
            else:
                friendly = "何かエラーが起こったみたい"
        else:
            friendly = "何かエラーが起こったみたい"
        # フレンドリーメッセージをアシスタントの返答として送出
        yield f"data: {json.dumps({'token': friendly})}\n\n"
        # TTS が有効ならフレンドリーメッセージも発声させる
        if tts_enabled and tts_available:
            enqueue_tts(friendly, tts_voice_path, req_id, tts_embedding_path, tts_embedding_forced)
            yield f"data: {json.dumps({'done': True, 'req_id': req_id, 'error_detail': err_str})}\n\n"
            # finished_audios の解放はポーリング側（audio_poll）に任せる
        else:
            yield f"data: {json.dumps({'done': True, 'req_id': None, 'error_detail': err_str})}\n\n"
            with finished_audios_lock:
                finished_audios.pop(req_id, None)


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")

    token = _reserve_normal_generation(request)
    user_text = req.message if req.message.strip() else " "
    state.memory.append({"role": "user", "content": user_text})

    try:
        settings = load_settings()
        epoch, revision = _conversation_snapshot()
        stream = stream_llm_with_tts(
            _build_llm_messages(settings), req.tts_enabled,
            memorize_user_text=user_text if req.memorize else None,
        )
        return StreamingResponse(
            _tracked_normal_stream(stream, token),
            media_type="text/event-stream",
            headers={"X-Conversation-Epoch": epoch, "X-Normal-Revision": str(revision)},
        )
    except Exception:
        _release_normal_generation(token)
        raise


@app.get("/initial_greeting")
def initial_greeting(request: Request, tts_enabled: bool = True):
    if not state.selected:
        raise HTTPException(400, "Character not selected")

    token = _reserve_normal_generation(request)
    try:
        settings = load_settings()
        state.memory.append({"role": "user", "content": _greeting_instruction(settings)})
        epoch, revision = _conversation_snapshot()
        return StreamingResponse(
            _tracked_normal_stream(stream_llm_with_tts(_build_llm_messages(settings), tts_enabled), token),
            media_type="text/event-stream",
            headers={"X-Conversation-Epoch": epoch, "X-Normal-Revision": str(revision)},
        )
    except Exception:
        _release_normal_generation(token)
        raise


@app.get("/audio_poll/{req_id}", name="audio_poll_get")
def audio_poll(req_id: str):
    """
    バックグラウンドTTS生成の進捗をポーリングするエンドポイント。
    - audios: 今この瞬間に出来上がっている音声(base64)リスト
    - finished: queued==completed で全音声生成完了
    """
    with finished_audios_lock:
        entry = finished_audios.get(req_id)
        if entry is None:
            return JSONResponse({"audios": [], "finished": True})

        audios = entry["audios"][:]
        entry["audios"].clear()
        q = entry["queued"]
        c = entry["completed"]
        finished = (q > 0 and q == c)

    if finished:
        # 全完了したらメモリ解放
        with finished_audios_lock:
            finished_audios.pop(req_id, None)
        print(f"[TTS] All {q} audio(s) polled and released for {req_id}")

    return JSONResponse({"audios": audios, "finished": finished})


@app.on_event("startup")
def on_startup():
    threading.Thread(target=open_browser, daemon=True).start()
    threading.Thread(target=_game_lease_reaper, daemon=True).start()
    threading.Thread(target=_vd_cleanup_work_dir, daemon=True).start()


# --- 自動応答: ユーザー役返答生成 ---
_DEFAULT_USER_REPLY_PROMPT = (
    "あなたはユーザー役のライターです。"
    "与えられた「キャラクターの最新発言」に対して、"
    "ユーザーが自然に返しそうな一言を1〜2文で作ってください。\n"
    "発言内容・質問・話題に具体的に反応すること。"
    "キャラの口調は真似しない。話し言葉で書く。"
    "返答テキストのみ出力し、前置きや説明は一切不要。"
)

@app.post("/user_reply_gen")
def user_reply_gen(request: Request):
    """自動応答用: ユーザー役の返答テキストを生成して返す"""
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")

    token = _reserve_normal_generation(request, bump_revision=False)
    try:
        return _user_reply_gen_reserved()
    finally:
        _release_normal_generation(token)


def _user_reply_gen_reserved():
    settings = load_settings()
    custom_prompt = (settings.get("auto_reply_user_prompt") or "").strip()
    user_prompt = (
        f"{_DEFAULT_USER_REPLY_PROMPT}\n\n{custom_prompt}" if custom_prompt
        else _DEFAULT_USER_REPLY_PROMPT
    )

    # キャラクターの最新発言を取得
    last_char_msg = ""
    for m in reversed(list(state.memory)):
        if m.get("role") == "assistant":
            last_char_msg = m.get("content", "").strip()
            break
    last_char_msg = acting.strip_directions(last_char_msg)

    if not last_char_msg:
        raise HTTPException(400, "キャラクターの発言履歴がありません")

    # ユーザー役プロンプトのみを system に設定する。
    # キャラのシステムプロンプトを含めると LLM がキャラ役を優先して
    # オウム返しになるため、意図的に除外している。
    # last_char_msg の文脈だけで十分なユーザー返答が生成できる。
    messages = [
        {"role": "system", "content": user_prompt},
        {"role": "user",   "content": f"キャラクターの最新発言:\n{last_char_msg}\n---\nユーザーの返答:"},
    ]

    try:
        model_name = LLM_MODEL or "local-model"
        resp = _llm_create(
            model=model_name,
            messages=messages,
            stream=False,
        )
        text = (resp.choices[0].message.content or "").strip()
        return {"text": text}
    except Exception as e:
        raise HTTPException(500, "自動応答の生成に失敗しました") from e


# --- 直接TTS (LLMを通さずTTSだけ実行) ---
_DEFAULT_SUMMARY_PROMPT = (
    "以下のWebページ本文を日本語で読み上げ用に要約してください。\n"
    "聴いて内容が理解できるよう、重要な情報（主題・主要な事実・結論）を漏らさず、"
    "自然な話し言葉の文章でまとめてください。\n"
    "箇条書きは使わず、段落を意識した読みやすい文体にしてください。\n"
    "分量の目安: 400〜800文字程度（元の内容が短い場合はそれに応じて短くして構いません）。"
)

class ReadUrlRequest(BaseModel):
    url:            str
    summarize:      bool = False
    summary_prompt: str  = ""   # 空=デフォルト使用


@app.post("/read_url")
def read_url(req: ReadUrlRequest):
    """URLの本文を抽出し、オプションでLLM要約して返す"""
    import trafilatura, json as _json, requests as _req
    from charset_normalizer import from_bytes as _from_bytes

    # フェッチ（charset-normalizer でエンコーディングを精密検出）
    try:
        r = _req.get(
            req.url, timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BridgeTTS/1.0)"},
        )
        r.raise_for_status()
    except Exception as e:
        raise HTTPException(400, f"URLの取得に失敗しました: {e}")

    import re as _re

    def _detect_encoding(resp) -> str:
        """HTTP ヘッダー → meta charset → charset-normalizer の順で検出"""
        # 1. HTTP Content-Type ヘッダーの charset
        ct = resp.headers.get("content-type", "")
        m = _re.search(r"charset=([^\s;]+)", ct, _re.IGNORECASE)
        enc = m.group(1).strip() if m else None

        # 2. HTML 先頭 2KB の meta charset
        if not enc:
            head = resp.content[:2048]
            m = _re.search(rb'charset=["\']?([^"\';\s>]+)', head, _re.IGNORECASE)
            enc = m.group(1).decode("ascii", errors="ignore").strip() if m else None

        if enc:
            # Shift-JIS 系のバリエーションを cp932 に統一
            enc_lower = enc.lower().replace("-", "").replace("_", "")
            if enc_lower in ("shiftjis", "sjis", "xsjis", "windows31j",
                             "cp932", "mskanji", "csshiftjis"):
                return "cp932"
            return enc

        # 3. charset-normalizer による統計的推定
        best = _from_bytes(resp.content).best()
        return best.first().encoding if best else "utf-8"

    enc = _detect_encoding(r)
    try:
        html_str = r.content.decode(enc, errors="replace")
    except (LookupError, Exception):
        html_str = r.content.decode("utf-8", errors="replace")

    # 本文抽出（メタデータ付き JSON 形式）
    meta_str = trafilatura.extract(
        html_str,
        output_format="json",
        include_links=False,
        include_tables=False,
        include_images=False,
    )
    if meta_str:
        meta_obj = _json.loads(meta_str)
        raw_text = meta_obj.get("text") or ""
        title    = meta_obj.get("title") or ""
    else:
        raw_text = ""
        title    = ""

    if not raw_text.strip():
        raise HTTPException(400, "本文の抽出に失敗しました（ペイウォール・JS必須のページは非対応）")

    text = raw_text.strip()

    # LLM要約（オプション）
    if req.summarize:
        excerpt = text[:6000]  # トークン上限対策
        prompt_text  = req.summary_prompt.strip() if req.summary_prompt.strip() else _DEFAULT_SUMMARY_PROMPT
        summary_user = f"{prompt_text}\n\n【本文】\n{excerpt}"
        try:
            resp = _llm_create(
                model=LLM_MODEL or "local-model",
                messages=[{"role": "user", "content": summary_user}],
                stream=False,
            )
            text = (resp.choices[0].message.content or "").strip() or text
        except Exception:
            pass  # 要約失敗時は原文をそのまま使用

    return {"title": title, "text": text, "summarized": req.summarize}


_DEFAULT_TEXT_SUMMARY_PROMPT = (
    "以下のテキストを日本語で読み上げ用に要約してください。\n"
    "聴いて内容が理解できるよう、重要な情報（主題・主要な事実・結論）を漏らさず、"
    "自然な話し言葉の文章でまとめてください。\n"
    "箇条書きは使わず、段落を意識した読みやすい文体にしてください。\n"
    "分量の目安: 400〜800文字程度（元の内容が短い場合はそれに応じて短くして構いません）。"
)

class SummarizeTextRequest(BaseModel):
    text:           str
    summary_prompt: str = ""

@app.post("/summarize_text")
def summarize_text_endpoint(req: SummarizeTextRequest):
    """プレーンテキストをLLMで要約して返す"""
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "テキストが空です")

    excerpt = text[:6000]
    prompt_text = req.summary_prompt.strip() if req.summary_prompt.strip() else _DEFAULT_TEXT_SUMMARY_PROMPT
    summary_user = f"{prompt_text}\n\n【本文】\n{excerpt}"
    try:
        resp = _llm_create(
            model=LLM_MODEL or "local-model",
            messages=[{"role": "user", "content": summary_user}],
            stream=False,
        )
        result = (resp.choices[0].message.content or "").strip()
        if not result:
            raise HTTPException(500, "要約の生成に失敗しました")
        return {"text": result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"要約エラー: {e}")


class DirectTTSRequest(BaseModel):
    text: str

@app.post("/tts_direct")
def tts_direct(req: DirectTTSRequest, request: Request):
    token = _reserve_normal_generation(request, bump_revision=False)
    try:
        return _tts_direct_reserved(req)
    finally:
        _release_normal_generation(token)


def _tts_direct_reserved(req: DirectTTSRequest):
    """入力テキストをそのままTTSに渡して音声を返す"""
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")
    voice_path = _character_voice_reference(state.selected)
    voice_source = _voice_source(state.selected)
    embedding_path = voice_source["embedding_path"]
    settings = load_settings()
    no_voice_mode = settings.get("no_voice_mode", "off")
    has_tts_source = (
        voice_path
        or embedding_path
        or no_voice_mode == "default_voice"
    )
    if not has_tts_source:
        raise HTTPException(400, "音声ファイルが設定されていません")

    text = clean_for_tts(req.text.strip())
    text = _acting_session(asmr=True).prepare(text)
    if not text:
        raise HTTPException(400, "テキストが空です")

    audio_b64 = generate_and_encode_tts(
        text, voice_path, embedding_path, embedding_forced=voice_source["embedding_forced"]
    )
    if audio_b64 is None:
        raise HTTPException(500, "TTS生成に失敗しました")

    return JSONResponse({"audio": audio_b64})


@app.delete("/audio_poll/{req_id}")
def audio_poll_cancel(req_id: str):
    with finished_audios_lock:
        finished_audios.pop(req_id, None)
    return JSONResponse({"status": "cancelled"})

@app.get("/settings")
def get_settings():
    """設定ファイルを読み込んで返す"""
    return JSONResponse(load_settings())


@app.post("/settings")
def post_settings(data: dict = Body(...)):
    """設定を保存する（ロック付き read-modify-write でレースコンディションを防ぐ）"""
    previous_auto_save = True
    updated_auto_save = True
    acting_changed = False
    version_changed = False
    with _settings_lock:
        current = load_settings()
        previous_auto_save = current.get("log_auto_save", True) is not False
        acting_changed = "acting_style" in data and current.get("acting_style", "tags") != data["acting_style"]
        version_changed = "tts_api_version" in data and current.get("tts_api_version", "auto") != data["tts_api_version"]
        current.update(data)
        updated_auto_save = current.get("log_auto_save", True) is not False
        save_settings(current)
    if not previous_auto_save and updated_auto_save:
        _game_engine.save_current_log()
    if version_changed:
        _refresh_embedding_support()
    if acting_changed or version_changed:
        _rebuild_system_message(current)
    return JSONResponse({"status": "ok"})


# ══════════════════════════════════════════════════════
#  ゲームモード API — 通常チャット・通常記憶から独立
# ══════════════════════════════════════════════════════
class _StrictGameModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GameStartRequest(_StrictGameModel):
    page_id: str
    conversation_epoch: str
    normal_revision: int
    request_id: str


class GameSaveRequest(_StrictGameModel):
    page_id: str
    revision: int
    request_id: str
    name: str


class GameLoadRequest(GameStartRequest):
    expected_game_id: str | None = None
    expected_revision: int | None = None


class GameInput(_StrictGameModel):
    kind: str
    interaction_id: str
    text: str | None = None
    choice_id: str | None = None

    @model_validator(mode="after")
    def _validate_shape(self):
        if len(self.interaction_id) > 128:
            raise ValueError("interaction_id is too long")
        if self.kind == "text":
            if self.text is None or self.choice_id is not None or len(self.text) > 2000:
                raise ValueError("invalid text input")
        elif self.kind == "choice":
            if not self.choice_id or self.text is not None or len(self.choice_id) > 128:
                raise ValueError("invalid choice input")
        else:
            raise ValueError("invalid input kind")
        return self


class GameTurnRequest(_StrictGameModel):
    page_id: str
    conversation_epoch: str
    revision: int
    request_id: str
    input: GameInput


class GameSuspendRequest(_StrictGameModel):
    page_id: str
    revision: int
    request_id: str


class GameResumeRequest(_StrictGameModel):
    page_id: str
    conversation_epoch: str
    revision: int
    request_id: str


class GameCloseRequest(_StrictGameModel):
    page_id: str
    request_id: str
    reason: str = "user"


class GameClosePageRequest(_StrictGameModel):
    page_id: str
    request_id: str


class GameLeaseRequest(_StrictGameModel):
    page_id: str


class GameAudioRequest(_StrictGameModel):
    page_id: str
    event_id: str
    revision: int
    request_id: str
    retry: bool = False


class GameLogExportRequest(_StrictGameModel):
    page_id: str


class ConversationViewResetRequest(_StrictGameModel):
    page_id: str
    conversation_epoch: str
    normal_revision: int
    request_id: str


def _capture_game_seed() -> dict:
    if not state.selected or not state.memory:
        raise HTTPException(400, detail={"code": "CHARACTER_NOT_SELECTED"})
    settings = load_settings()
    # This renders pre-game long-term memory only when memory_enabled is on.
    system_messages = _build_llm_messages(settings)
    system_prompt = system_messages[0]["content"] if system_messages else state.memory[0]["content"]
    greeting = _greeting_instruction(settings)
    history = [
        {"role": item.get("role"), "content": item.get("content", "")}
        for item in state.memory[1:]
        if item.get("role") in {"user", "assistant"}
        and item.get("content")
        and not (item.get("role") == "user" and item.get("content") == greeting)
    ]
    history = history[-24:]
    while len(json.dumps(history, ensure_ascii=False).encode("utf-8")) > 24_000 and len(history) > 2:
        del history[:2]
    long_memory = load_memory(state.selected["name"]) if settings.get("memory_enabled", True) else None
    selected = copy.deepcopy(state.selected)
    voice_source = _voice_source(selected)
    has_embedding = bool(voice_source["embedding_path"])
    has_tts = bool(selected.get("has_voice") or has_embedding or settings.get("no_voice_mode") == "default_voice")
    return {
        "character_id": os.path.abspath(selected.get("prompt", selected.get("name", ""))),
        "character_name": selected.get("name", ""),
        "system_prompt": system_prompt,
        "normal_history": history,
        "long_term_memory": long_memory,
        "memory_enabled": bool(settings.get("memory_enabled", True)),
        "started_context": {"time": time.strftime("%Y-%m-%d %H:%M:%S")},
        "voice": {
            "voice_path": None if voice_source["embedding_forced"] else (
                _character_voice_reference(selected) if selected.get("has_voice") else None
            ),
            "embedding_path": voice_source["embedding_path"] if has_embedding else None,
            "tts_available": has_tts,
        },
    }


def _game_lease_reaper():
    while True:
        time.sleep(60)
        _game_engine.cleanup_expired()


@app.get("/conversation/status")
def conversation_status(request: Request):
    page_id = request.headers.get("X-Bridge-Page-Id")
    activity = _game_engine.activity()
    with _conversation_gate:
        return {
            "conversation_epoch": _conversation_epoch,
            "normal_revision": _normal_revision,
            "busy": bool(_normal_generations) or activity in {"starting", "resolving"},
            "game_active": activity in {"starting", "active", "resolving"},
            "game_suspended": activity == "suspended" and bool(_game_engine.current(page_id or "")),
        }


@app.post("/conversation/view-reset")
def conversation_view_reset(req: ConversationViewResetRequest):
    now = time.time()
    for key, (_, _, expiry) in list(_view_reset_records.items()):
        if expiry <= now:
            _view_reset_records.pop(key, None)
    record_key = (req.page_id, req.request_id)
    payload_hash = json.dumps(req.model_dump(), sort_keys=True, ensure_ascii=False)
    with _conversation_gate:
        prior = _view_reset_records.get(record_key)
        if prior:
            if prior[0] != payload_hash:
                raise HTTPException(409, detail={"code": "REQUEST_ID_REUSED"})
            return prior[1]
        if req.conversation_epoch != _conversation_epoch or req.normal_revision != _normal_revision:
            raise HTTPException(409, detail={"code": "STALE_CONVERSATION"})
        result = _conversation_transition(page_id=req.page_id, epoch=req.conversation_epoch, view_reset=True)
        _view_reset_records[record_key] = (payload_hash, result, now + 300)
        return result


def _game_stream_response(operation, phase: str):
    """Stream public previews; generation survives disconnect for idempotent recovery."""
    events = queue.Queue(maxsize=128)
    disconnected = threading.Event()

    def emit(event):
        if disconnected.is_set():
            return
        # Previews are full text snapshots, so a slow reader can skip old snapshots.
        if events.full():
            try:
                events.get_nowait()
            except queue.Empty:
                pass
        events.put_nowait(event)

    def run():
        try:
            emit({"type": "phase", "phase": phase})
            result = operation(emit)
            emit({"type": "result", "result": result})
        except GameError as error:
            emit({"type": "error", "code": error.code, "status": error.status_code})
        except HTTPException as error:
            detail = error.detail if isinstance(error.detail, dict) else {}
            emit({"type": "error", "code": detail.get("code", "INVALID_REQUEST"), "status": error.status_code})
        except Exception as error:
            print(f"[Game] Streaming request failed: {type(error).__name__}")
            emit({"type": "error", "code": "INTERNAL_ERROR", "status": 500})

    def body():
        threading.Thread(target=run, daemon=True).start()
        try:
            while True:
                try:
                    event = events.get(timeout=10)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                if event["type"] in {"result", "error"}:
                    return
        finally:
            disconnected.set()

    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/game/start")
def game_start(req: GameStartRequest, stream: bool = False):
    def operation(emit):
        return _game_engine.start(
            page_id=req.page_id, conversation_epoch=req.conversation_epoch,
            normal_revision=req.normal_revision, request_id=req.request_id,
            seed=_capture_game_seed, on_event=emit,
        )
    return _game_stream_response(operation, "opening") if stream else operation(None)


@app.get("/game/saves")
def game_saves():
    return _game_save_store.list()


@app.post("/game/saves/{save_id}/load")
def game_load(save_id: str, req: GameLoadRequest):
    return _game_engine.load(_game_save_store, save_id, **req.model_dump())


@app.post("/game/{game_id}/save")
def game_save(game_id: str, req: GameSaveRequest):
    return _game_engine.save(_game_save_store, game_id, **req.model_dump())


@app.post("/game/{game_id}/turn")
def game_turn(game_id: str, req: GameTurnRequest, stream: bool = False):
    def operation(emit):
        return _game_engine.submit(
            game_id, page_id=req.page_id, conversation_epoch=req.conversation_epoch,
            revision=req.revision, request_id=req.request_id,
            request_input=req.input.model_dump(exclude_none=True), on_event=emit,
        )
    return _game_stream_response(operation, "resolve") if stream else operation(None)


@app.get("/game/{game_id}")
def game_view(game_id: str, page_id: str):
    return _game_engine.view(game_id, page_id)


@app.get("/game/{game_id}/requests/{request_id}")
def game_request_result(game_id: str, request_id: str, page_id: str):
    return _game_engine.request_result(game_id, page_id, request_id)


@app.post("/game/{game_id}/suspend")
def game_suspend(game_id: str, req: GameSuspendRequest):
    return _game_engine.suspend(game_id, page_id=req.page_id, revision=req.revision, request_id=req.request_id)


@app.post("/game/{game_id}/resume")
def game_resume(game_id: str, req: GameResumeRequest):
    return _game_engine.resume(
        game_id, page_id=req.page_id, conversation_epoch=req.conversation_epoch,
        revision=req.revision, request_id=req.request_id,
    )


@app.post("/game/{game_id}/close", status_code=204)
def game_close(game_id: str, req: GameCloseRequest):
    _game_engine.close(game_id, page_id=req.page_id, request_id=req.request_id)
    return Response(status_code=204)


@app.post("/game/close-page", status_code=204)
def game_close_page(req: GameClosePageRequest):
    _game_engine.close_page(req.page_id)
    return Response(status_code=204)


@app.post("/game/{game_id}/lease", status_code=204)
def game_lease(game_id: str, req: GameLeaseRequest):
    _game_engine.lease(game_id, req.page_id)
    return Response(status_code=204)


@app.post("/game/{game_id}/audio")
def game_audio(game_id: str, req: GameAudioRequest):
    if not load_settings().get("tts_enabled", True):
        raise HTTPException(400, detail={"code": "TTS_DISABLED"})
    record = _game_engine.audio_payload(
        game_id, req.page_id, req.event_id, req.revision, req.request_id, retry=req.retry,
    )
    req_id = record["audio_req_id"]
    if not record.get("already_started"):
        with finished_audios_lock:
            finished_audios.setdefault(req_id, {"audios": [], "queued": 0, "completed": 0})
        try:
            prepared = _acting_session().prepare(record["text"])
            enqueue_tts(prepared if prepared else record["text"], record["voice_path"], req_id, record["embedding_path"])
        except Exception as exc:
            with finished_audios_lock:
                finished_audios.pop(req_id, None)
            raise HTTPException(502, detail={"code": "TTS_FAILED"}) from exc
    return {"req_id": req_id}


@app.post("/game/{game_id}/log/export")
def game_log_export(game_id: str, req: GameLogExportRequest):
    content, filename = _game_engine.export_log(game_id, req.page_id)
    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --- プロンプトファイル一覧 ---
@app.get("/prompts")
def list_prompts():
    """prompts/ フォルダ内の .txt ファイル一覧を返す。"""
    os.makedirs(PROMPTS_DIR, exist_ok=True)
    files = sorted([
        f for f in os.listdir(PROMPTS_DIR)
        if f.endswith(".txt") and os.path.isfile(os.path.join(PROMPTS_DIR, f))
    ])
    return JSONResponse(files)


@app.get("/acting_directions")
def get_acting_directions():
    settings = load_settings()
    return JSONResponse({
        "profile": tts_api_version,
        "format": _acting_format(settings),
        "style": settings.get("acting_style", "tags"),
        "items": acting.items_for_client(),
    })


@app.get("/prompts/{filename}")
def get_prompt(filename: str):
    """プロンプトファイルの内容を返す。"""
    # パストラバーサル防止
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid filename")
    fpath = os.path.join(PROMPTS_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(404, "File not found")
    with open(fpath, "r", encoding="utf-8") as f:
        content_text = f.read()
    return JSONResponse({"filename": filename, "content": content_text})


# ══════════════════════════════════════════════════════
#  TTS設定 API
# ══════════════════════════════════════════════════════

@app.get("/tts_config")
def get_tts_config_api(version: str = ""):
    """TTS詳細設定を返す。version="v2"|"v3"|"v4"|"v5" で指定（省略時は全体）"""
    cfg = load_tts_config()
    if version in DEFAULT_TTS_CONFIG:
        return JSONResponse(cfg.get(version, {}))
    return JSONResponse(cfg, headers={"X-TTS-API-Version": tts_api_version if tts_client is not None else ""})


def _validate_tts_config_patch(version: str, patch: dict) -> dict:
    if not isinstance(patch, dict):
        raise HTTPException(422, "TTS settings must be an object")
    patch = dict(patch)
    checkpoint_key = f"checkpoint_{version}"
    if checkpoint_key in patch and not isinstance(patch[checkpoint_key], str):
        raise HTTPException(422, "Checkpoint must be a string")
    if "num_steps" in patch:
        steps = patch["num_steps"]
        if steps == "" and version in {"v4", "v5"}:
            pass
        elif isinstance(steps, bool) or not re.fullmatch(r"[1-9]\d*", str(steps)):
            raise HTTPException(422, "Steps must be a positive integer (or blank for v4 or v5)")
        else:
            patch["num_steps"] = int(steps)
    if "t_schedule_mode" in patch and patch["t_schedule_mode"] not in ("linear", "sway"):
        raise HTTPException(422, "Unknown sampling schedule")
    if "sway_coeff" in patch:
        coefficient = patch["sway_coeff"]
        if isinstance(coefficient, bool) or not isinstance(coefficient, (int, float)) or not math.isfinite(coefficient) or not -1 <= coefficient <= 1.5:
            raise HTTPException(422, "Sway coefficient must be between -1 and 1.5")
    if "model_presets" in patch:
        presets = patch["model_presets"]
        if not isinstance(presets, list):
            raise HTTPException(422, "Model presets must be a list")
        cleaned = []
        names, checkpoints = set(), set()
        for entry in presets:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not isinstance(entry.get("checkpoint"), str):
                raise HTTPException(422, "Model presets require a name and checkpoint")
            name, checkpoint = entry["name"].strip(), entry["checkpoint"].strip()
            if not 1 <= len(name) <= 80 or not 1 <= len(checkpoint) <= 2048 or name in names or checkpoint in checkpoints:
                raise HTTPException(422, "Model presets must have unique, nonempty names and checkpoints")
            names.add(name)
            checkpoints.add(checkpoint)
            cleaned.append({"name": name, "checkpoint": checkpoint})
        patch["model_presets"] = cleaned
    return patch

@app.post("/tts_config")
def post_tts_config_api(data: dict = Body(...)):
    """TTS詳細設定を保存する。
    {"version": "v2", ...params} または {"v2": {...}, "v3": {...}} 形式を受け付ける"""
    global TTS_CONFIG
    current = load_tts_config()

    if "version" in data:
        # バージョン指定形式: {"version": "v2", "num_steps": 10, ...}
        ver = data["version"]
        if ver not in DEFAULT_TTS_CONFIG:
            raise HTTPException(422, "Unknown TTS API profile")
        current[ver].update(_validate_tts_config_patch(ver, {k: v for k, v in data.items() if k != "version"}))
    elif any(version in data for version in DEFAULT_TTS_CONFIG):
        # 全体形式: {"v2": {...}, "v3": {...}}
        for ver in DEFAULT_TTS_CONFIG:
            if ver in data:
                current[ver].update(_validate_tts_config_patch(ver, data[ver]))
    else:
        # バージョン指定なし: 現在の tts_api_version に適用
        ver = tts_api_version if tts_api_version in DEFAULT_TTS_CONFIG else "v2"
        current[ver].update(_validate_tts_config_patch(ver, data))

    save_tts_config(current)
    TTS_CONFIG = current
    return JSONResponse({"status": "ok"})


# ══════════════════════════════════════════════════════
#  吹き出し再生成 API (文章分割 + バッチTTS)
# ══════════════════════════════════════════════════════

class TtsRegenRequest(BaseModel):
    text: str

@app.post("/tts_regen")
def tts_regen(req: TtsRegenRequest):
    """テキストをsettingsの文章数に従って分割・バッチキューに積み req_id を返す。
    フロントエンドは /audio_poll/{req_id} でポーリングして音声を受け取る。"""
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")
    voice_path = _character_voice_reference(state.selected)
    voice_source = _voice_source(state.selected)
    embedding_path = voice_source["embedding_path"]
    settings = load_settings()
    no_voice_mode = settings.get("no_voice_mode", "off")
    has_tts_source = (
        voice_path
        or embedding_path
        or no_voice_mode == "default_voice"
    )
    if not has_tts_source:
        raise HTTPException(400, "音声ファイルが設定されていません")

    text = req.text.strip()
    if not text:
        raise HTTPException(400, "テキストが空です")

    settings = load_settings()
    tts_batch_size: int = settings.get("tts_batch_size", 0)
    session = _acting_session(asmr=True)

    req_id = f"regen_{int(time.time() * 1000)}"
    with finished_audios_lock:
        finished_audios[req_id] = {"audios": [], "queued": 0, "completed": 0}

    # ── 文章分割 (stream_llm_with_tts と同じロジック) ──
    sentences = split_text_sentences(text, settings)
    if not sentences:
        sentences = [text]

    # ── バッチキューに積む ──
    def enqueue_batch(chunk: list[str]):
        combined = "".join(chunk)
        s = clean_for_tts(combined)
        s = session.prepare(s)
        if len(s) > 1:
            enqueue_tts(s, voice_path, req_id, embedding_path, voice_source["embedding_forced"])

    if tts_batch_size == 0:
        enqueue_batch(sentences)
    else:
        while len(sentences) >= tts_batch_size:
            enqueue_batch(sentences[:tts_batch_size])
            sentences = sentences[tts_batch_size:]
        if sentences:
            enqueue_batch(sentences)

    with finished_audios_lock:
        queued = finished_audios[req_id]["queued"]

    if queued == 0:
        with finished_audios_lock:
            finished_audios.pop(req_id, None)
        raise HTTPException(500, "TTSキューへの登録に失敗しました")

    return JSONResponse({"req_id": req_id})


# ══════════════════════════════════════════════════════
#  音声エクスポート / ファイルを場所で開く API
# ══════════════════════════════════════════════════════

EXPORTS_DIR = "exports"
LOG_DIR     = "log"
OUTPUT_DIR  = "output"


# ── エクスポート用ヘルパー ────────────────────────────────────────────────

def combine_wavs_bytes(wav_bytes_list: list) -> bytes:
    """複数のWAVバイト列を連結してひとつのWAVバイト列にする"""
    import wave, io
    if not wav_bytes_list:
        return b""
    if len(wav_bytes_list) == 1:
        return wav_bytes_list[0]
    params = None
    all_frames = []
    for wb in wav_bytes_list:
        with wave.open(io.BytesIO(wb)) as wf:
            if params is None:
                params = wf.getparams()
            all_frames.append(wf.readframes(wf.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setparams(params)
        for frames in all_frames:
            wf.writeframes(frames)
    return out.getvalue()


def get_ffmpeg_cmd(settings: dict) -> str | None:
    """設定に基づいて使用するffmpegコマンドを返す。利用不可なら None。"""
    import shutil
    path_enabled = settings.get("ffmpeg_path_enabled", False)
    path_val     = settings.get("ffmpeg_path", "").strip()
    cmd = path_val if (path_enabled and path_val) else "ffmpeg"
    if shutil.which(cmd) or (os.path.isfile(cmd) and os.access(cmd, os.X_OK)):
        return cmd
    return None


def convert_wav_to_mp3(wav_bytes: bytes, ffmpeg_cmd: str) -> bytes:
    """WAVバイト列をMP3バイト列に変換する"""
    result = subprocess.run(
        [ffmpeg_cmd, "-y", "-f", "wav", "-i", "pipe:0",
         "-codec:a", "libmp3lame", "-q:a", "2", "-f", "mp3", "pipe:1"],
        input=wav_bytes, capture_output=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stdout


def make_export_filename(char_name: str, text: str, ext: str) -> str:
    """キャラ名-タイムスタンプ-セリフ冒頭.ext 形式のファイル名を返す"""
    safe_char = re.sub(r'[\\/:*?"<>| ]', '_', char_name)
    head = re.sub(r'[\\/:*?"<>|\s\n\r]', '', text[:15]).strip("_")
    if not head:
        head = "audio"
    timestamp = int(time.time() * 1000)
    return f"{safe_char}-{timestamp}-{head}.{ext}"


def _split_into_batches(text: str, tts_batch_size: int) -> list[str]:
    """tts_batch_size に従ってテキストをバッチリストに分割する（tts_regen と同ロジック）"""
    sentences = split_text_sentences(text, load_settings())

    if not sentences:
        return [text] if text.strip() else []

    if tts_batch_size == 0:
        return ["".join(sentences)]

    batches: list[str] = []
    while len(sentences) >= tts_batch_size:
        batches.append("".join(sentences[:tts_batch_size]))
        sentences = sentences[tts_batch_size:]
    if sentences:
        batches.append("".join(sentences))
    return batches


class TtsExportRequest(BaseModel):
    text: str

@app.post("/tts_export")
def tts_export(req: TtsExportRequest):
    """テキストをTTSで生成(バッチ分割→WAV結合→任意でMP3変換)してファイルとして保存。"""
    if not state.selected:
        raise HTTPException(400, "キャラクターが選択されていません")
    voice_path = _character_voice_reference(state.selected)
    voice_source = _voice_source(state.selected)
    embedding_path = voice_source["embedding_path"]
    settings = load_settings()
    no_voice_mode = settings.get("no_voice_mode", "off")
    has_tts_source = (
        voice_path
        or embedding_path
        or no_voice_mode == "default_voice"
    )
    if not has_tts_source:
        raise HTTPException(400, "音声ファイルが設定されていません")

    text = req.text.strip()
    if not text:
        raise HTTPException(400, "テキストが空です")

    settings      = load_settings()
    tts_batch_size = settings.get("tts_batch_size", 0)
    session = _acting_session(asmr=True)

    # バッチ分割して各バッチをTTS生成
    batches = _split_into_batches(text, tts_batch_size)
    wav_bytes_list: list[bytes] = []
    for batch_text in batches:
        s = clean_for_tts(batch_text)
        s = session.prepare(s)
        if len(s) <= 1:
            continue
        audio_b64 = generate_and_encode_tts(
            s, voice_path, embedding_path, embedding_forced=voice_source["embedding_forced"]
        )
        if audio_b64 is None:
            raise HTTPException(500, "TTS生成に失敗しました")
        wav_bytes_list.append(base64.b64decode(audio_b64))

    if not wav_bytes_list:
        raise HTTPException(500, "TTS生成に失敗しました")

    # WAV結合
    combined = combine_wavs_bytes(wav_bytes_list)

    # ffmpeg MP3変換（設定が有効かつffmpegが使える場合）
    ext  = "wav"
    mime = "audio/wav"
    ffmpeg_to_mp3 = settings.get("ffmpeg_to_mp3", False)
    ffmpeg_cmd    = get_ffmpeg_cmd(settings)
    if ffmpeg_to_mp3 and ffmpeg_cmd:
        try:
            combined = convert_wav_to_mp3(combined, ffmpeg_cmd)
            ext  = "mp3"
            mime = "audio/mpeg"
        except Exception as e:
            print(f"[ffmpeg] MP3変換失敗、WAVで出力: {e}")

    # 保存
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    char_name = state.selected.get("name", "unknown")
    filename  = make_export_filename(char_name, text, ext)
    filepath  = os.path.join(EXPORTS_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(combined)

    audio_b64 = base64.b64encode(combined).decode("utf-8")
    return JSONResponse({
        "audio":    audio_b64,
        "filename": filename,
        "filepath": os.path.abspath(filepath),
        "format":   ext,
    })


@app.get("/check_ffmpeg")
def check_ffmpeg():
    """ffmpegが使用可能か確認する"""
    settings  = load_settings()
    cmd       = get_ffmpeg_cmd(settings)
    return JSONResponse({"available": cmd is not None, "cmd": cmd or ""})


@app.get("/tts_export/{filename}")
def download_tts_export(filename: str):
    """保存済みエクスポートWAVをブラウザにダウンロードさせる"""
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid filename")
    filepath = os.path.join(EXPORTS_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(404, "File not found")
    return FileResponse(filepath, media_type="audio/wav", filename=filename)


class OpenLocationRequest(BaseModel):
    filepath: str

@app.post("/open_file_location")
def open_file_location(req: OpenLocationRequest):
    """サーバーホスト上のOSファイルマネージャーで指定ファイルを選択した状態で開く"""
    filepath = req.filepath
    if not os.path.exists(filepath):
        raise HTTPException(404, "File not found")
    try:
        import platform
        system = platform.system()
        if system == "Windows":
            subprocess.Popen(f'explorer /select,"{filepath}"', shell=True)
        elif system == "Darwin":
            subprocess.Popen(["open", "-R", filepath])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(filepath)])
        return JSONResponse({"status": "ok"})
    except Exception as e:
        raise HTTPException(500, f"Failed to open file location: {e}")


# ══════════════════════════════════════════════════════
#  接続設定 API (一時的・再起動で失われる)
# ══════════════════════════════════════════════════════

@app.get("/api_config")
def get_api_config():
    """現在の接続設定を返す（設定ファイルの値 + 環境変数の状態）"""
    settings = load_settings()
    return JSONResponse({
        # LLM設定
        "llm_use_env":     settings.get("llm_use_env", False),
        "llm_preset":      settings.get("llm_preset", "lm-studio"),
        "llm_host":        settings.get("llm_host", "localhost"),
        "llm_port":        settings.get("llm_port", 1234),
        "llm_path":        settings.get("llm_path", "/v1"),
        "llm_api_key":     settings.get("llm_api_key", "lm-studio"),
        "llm_model":       settings.get("llm_model", ""),
        "llm_temperature":      settings.get("llm_temperature", ""),
        "llm_presence_penalty": settings.get("llm_presence_penalty", ""),
        "llm_thinking":         settings.get("llm_thinking", "off"),
        "llm_load_exclusive":   settings.get("llm_load_exclusive", True),
        "llm_api_url":     LLM_API_URL,   # 現在実際に使用中のURL
        # TTS設定
        "tts_use_env":     settings.get("tts_use_env", False),
        "tts_host":        settings.get("tts_host", "localhost"),
        "tts_port":        settings.get("tts_port", 7860),
        "tts_api_url":     TTS_API_URL,   # 現在実際に使用中のURL
        # ボイスデザイン（VoiceDesign）設定
        "vd_host":         settings.get("vd_host", "localhost"),
        "vd_port":         settings.get("vd_port", 7861),
        "vd_api_url":      VD_API_URL,
        # 接続の共通設定
        "localhost_as_ipv4": settings.get("localhost_as_ipv4", True),
        # 環境変数の現在値
        "env_llm_api_url": _ENV_LLM_API_URL,
        "env_tts_api_url": _ENV_TTS_API_URL,
        # CHAR_DIR 環境変数の状態（後方互換）
        "char_dir_active": bool(CHAR_DIR_ENV),
        "char_dir_value":  CHAR_DIR_ENV or "",
    })


@app.post("/api_config")
def post_api_config(data: dict = Body(...)):
    """接続設定を変更してファイルに永続化する。"""
    global LLM_API_URL, TTS_API_URL, VD_API_URL, LLM_API_KEY, LLM_MODEL, client, tts_client, vd_client

    settings = load_settings()
    changed  = []

    # ── 接続の共通設定（変わったら LLM / TTS / ボイスデザイン のURLをすべて作り直す）──
    conn_changed = "localhost_as_ipv4" in data
    if conn_changed:
        settings["localhost_as_ipv4"] = bool(data["localhost_as_ipv4"])
        changed.append("connection")

    # ── LLM設定 ──
    llm_fields = ["llm_use_env", "llm_preset", "llm_host", "llm_port",
                  "llm_path", "llm_api_key", "llm_model",
                  "llm_temperature", "llm_presence_penalty", "llm_thinking"]
    llm_changed = any(f in data for f in llm_fields) or conn_changed
    if llm_changed:
        for f in llm_fields:
            if f in data:
                settings[f] = data[f]
        new_url = _build_llm_url(settings)
        new_key = (settings.get("llm_api_key") or "lm-studio")
        new_model = (settings.get("llm_model") or "")
        LLM_API_URL = new_url
        LLM_API_KEY = new_key
        LLM_MODEL   = new_model
        client = OpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY)
        changed.append("llm")
        print(f"[API Config] LLM -> {LLM_API_URL}, key={LLM_API_KEY!r}, model={LLM_MODEL!r}")

    # ── TTS設定 ──
    tts_fields = ["tts_use_env", "tts_host", "tts_port"]
    tts_changed = any(f in data for f in tts_fields) or conn_changed
    if tts_changed:
        for f in tts_fields:
            if f in data:
                settings[f] = data[f]
        new_tts_url = _build_tts_url(settings)
        TTS_API_URL = new_tts_url
        tts_client  = None   # 次回 get_tts_client() 呼び出しで再接続
        changed.append("tts")
        print(f"[API Config] TTS -> {TTS_API_URL}")

    # ── ボイスデザイン（VoiceDesign）設定 ──
    vd_fields = ["vd_host", "vd_port"]
    if any(f in data for f in vd_fields) or conn_changed:
        for f in vd_fields:
            if f in data:
                settings[f] = data[f]
        VD_API_URL = _build_vd_url(settings)
        vd_client  = None   # 次回 get_vd_client() 呼び出しで再接続
        changed.append("vd")
        print(f"[API Config] VoiceDesign -> {VD_API_URL}")

    save_settings(settings)
    if tts_changed:
        _refresh_embedding_support()
        _rebuild_system_message(settings)
    return JSONResponse({"status": "ok", "changed": changed})


@app.get("/llm_presets")
def get_llm_presets():
    """LLMサーバプリセット一覧を返す"""
    return JSONResponse(LLM_PRESETS)


@app.get("/llm_models")
def get_llm_models():
    """LLMサーバから利用可能なモデル一覧を取得する。サーバが落ちていても空配列を返す。"""
    try:
        models = client.models.list()
        return JSONResponse({"models": [m.id for m in models.data], "error": None})
    except Exception as e:
        return JSONResponse({"models": [], "error": str(e)})


class LlmModelsRequest(BaseModel):
    llm_use_env: bool = False
    llm_host:    str = ""
    llm_port:    int | None = None
    llm_path:    str = ""
    llm_api_key: str = ""
    localhost_as_ipv4: bool | None = None   # None=保存済みの設定に従う


@app.post("/llm_models")
def post_llm_models(req: LlmModelsRequest):
    """環境設定の画面に入力中（未保存）の接続先からモデル一覧を取得する。
    プリセットを選んだ直後でも、適用前にその接続先のモデルを選べるようにするため。"""
    url = _build_llm_url(req.model_dump())
    key = req.llm_api_key.strip() or "lm-studio"
    try:
        probe = OpenAI(base_url=url, api_key=key, timeout=10.0, max_retries=0)
        models = probe.models.list()
        return JSONResponse({"models": [m.id for m in models.data], "error": None})
    except Exception as e:
        return JSONResponse({"models": [], "error": str(e)})


# ── LLMサーバの管理API (モデルのロード状態取得・ロード・アンロード) ──
_LLM_ADMIN_PRESETS = ("lm-studio", "ollama", "text-gen-webui")
_LLM_PRESET_ALIASES = {"lm-studio-bionic": "lm-studio"}   # 管理APIが同じ形のプリセット
_LLM_LOAD_TIMEOUT  = 600   # モデルのロード完了待ち (秒)


def _llm_admin_target(settings: dict) -> tuple[str, str, str]:
    """(プリセットID, 管理APIのベースURL, APIキー) を返す。
    管理APIが同じ形のプリセット（LM Studio Bionic など）は、元のプリセットIDに読み替えて返す。"""
    preset = settings.get("llm_preset", "lm-studio")
    preset = _LLM_PRESET_ALIASES.get(preset, preset)
    host   = _connect_host(settings.get("llm_host"), settings)
    port   = settings.get("llm_port") or 1234
    key    = (settings.get("llm_api_key") or "").strip()
    return preset, f"http://{host}:{port}", key


def _llm_admin_request(url: str, body=None, *, post: bool = False, key: str = "", timeout: float = 10):
    """LLMサーバの管理APIを呼び、JSON応答を返す (空・非JSONの応答は {})"""
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if post or body is not None:
        data = json.dumps(body).encode() if body is not None else b""
        headers["Content-Type"] = "application/json"
    req = _urllib_req.Request(url, data=data, headers=headers,
                              method="POST" if data is not None else "GET")
    with _urllib_req.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    try:
        return json.loads(raw) if raw.strip() else {}
    except ValueError:
        return {}


def _llm_admin_error_text(e: Exception) -> str:
    """管理APIのエラーを表示用の短い文字列にする (HTTPエラーは応答本文も含める)"""
    if isinstance(e, _urllib_err.HTTPError):
        try:
            detail = e.read().decode("utf-8", "replace").strip()
        except Exception:
            detail = ""
        return f"HTTP {e.code} {detail[:200]}".strip()
    return str(e)


def _llm_model_name_key(name: str) -> str:
    """モデル名の比較用キー (Ollama のタグ省略 = :latest を同一視する)"""
    name = (name or "").strip()
    return name if ":" in name else name + ":latest"


def _llm_is_same_model(entry: dict, model: str) -> bool:
    target = _llm_model_name_key(model)
    return any(_llm_model_name_key(entry.get(k, "")) == target for k in ("id", "model"))


def _llm_loaded_models(preset: str, base: str, key: str) -> list[dict]:
    """ロード済みLLMの一覧 [{"id", "model", "context_length"}] を返す。埋め込みモデルは含めない。"""
    if preset == "lm-studio":
        try:
            raw = _llm_admin_request(f"{base}/api/v1/models", key=key, timeout=5)
        except _urllib_err.HTTPError as e:
            if e.code != 404:
                raise
            raw = None
        if raw is not None:
            loaded = []
            for m in (raw.get("models") or []) if isinstance(raw, dict) else []:
                if not isinstance(m, dict) or m.get("type") == "embedding":
                    continue
                for inst in m.get("loaded_instances") or []:
                    if isinstance(inst, dict) and inst.get("id"):
                        loaded.append({
                            "id": inst["id"],
                            "model": m.get("key") or inst["id"],
                            "context_length": (inst.get("config") or {}).get("context_length"),
                        })
            return loaded
        # 旧バージョンの LM Studio (v1 API なし)
        raw = _llm_admin_request(f"{base}/api/v0/models", key=key, timeout=5)
        models_list = raw.get("data", []) if isinstance(raw, dict) else raw
        return [
            {"id": m["id"], "model": m["id"], "context_length": m.get("loaded_context_length")}
            for m in (models_list if isinstance(models_list, list) else [])
            if isinstance(m, dict) and m.get("id") and m.get("state") == "loaded"
            and m.get("type") != "embeddings"
        ]

    if preset == "ollama":
        raw = _llm_admin_request(f"{base}/api/ps", key=key, timeout=5)
        loaded = []
        for m in (raw.get("models") or []) if isinstance(raw, dict) else []:
            name = isinstance(m, dict) and (m.get("name") or m.get("model"))
            if name:
                loaded.append({"id": name, "model": name, "context_length": m.get("context_length")})
        return loaded

    if preset == "text-gen-webui":
        raw = _llm_admin_request(f"{base}/v1/internal/model/info", key=key, timeout=5)
        name = raw.get("model_name") if isinstance(raw, dict) else None
        if name and name != "None":
            return [{"id": name, "model": name, "context_length": None}]
        return []

    raise ValueError(f"{preset} はモデル管理に対応していません")


def _llm_unload_instance(preset: str, base: str, key: str, instance_id: str) -> None:
    if preset == "lm-studio":
        _llm_admin_request(f"{base}/api/v1/models/unload", {"instance_id": instance_id}, key=key)
    elif preset == "ollama":
        # keep_alive: 0 でモデルをVRAMから解放
        _llm_admin_request(f"{base}/api/generate", {"model": instance_id, "keep_alive": 0}, key=key)
    else:
        _llm_admin_request(f"{base}/v1/internal/model/unload", post=True, key=key)


class LlmAdminTarget(BaseModel):
    """環境設定の画面に入力中（未保存）の接続先。省略した項目は保存済みの設定を使う。"""
    llm_preset:  str | None = None
    llm_host:    str | None = None
    llm_port:    int | None = None
    llm_api_key: str | None = None
    llm_model:   str | None = None
    localhost_as_ipv4: bool | None = None


def _llm_admin_settings(target: LlmAdminTarget | None) -> dict:
    settings = load_settings()
    if target is not None:
        settings.update(target.model_dump(exclude_none=True))
    return settings


def _llm_loaded_response(settings: dict):
    preset, base, key = _llm_admin_target(settings)
    if preset not in _LLM_ADMIN_PRESETS:
        return JSONResponse({"supported": False, "loaded": [], "error": None})
    try:
        return JSONResponse({"supported": True, "loaded": _llm_loaded_models(preset, base, key), "error": None})
    except Exception as e:
        return JSONResponse({"supported": True, "loaded": [], "error": _llm_admin_error_text(e)})


@app.get("/llm_loaded")
def llm_loaded():
    """LLMサーバにロード済みのモデル一覧を返す (非対応プリセットは supported=False)"""
    return _llm_loaded_response(load_settings())


@app.post("/llm_loaded")
def post_llm_loaded(target: LlmAdminTarget):
    """環境設定の画面に入力中（未保存）の接続先について、ロード済みのモデル一覧を返す"""
    return _llm_loaded_response(_llm_admin_settings(target))


class LlmLoadRequest(BaseModel):
    model: str
    unload_others: bool = True   # True=他のロード済みモデルを先にアンロードする


@app.post("/llm_load")
def llm_load(req: LlmLoadRequest):
    """選択したモデルをLLMサーバへ明示的にロードし、使用モデルとして保存する。
    ロード完了まで応答を返さない (モデルによっては数十秒以上かかる)。"""
    global LLM_MODEL
    model = req.model.strip()
    if not model:
        return JSONResponse({"ok": False, "message": "ロードするモデルを選択してください"})
    preset, base, key = _llm_admin_target(load_settings())
    if preset not in _LLM_ADMIN_PRESETS:
        return JSONResponse({"ok": False, "message": f"{preset} はモデルのロードに対応していません"})

    try:
        loaded  = _llm_loaded_models(preset, base, key)
        already = any(_llm_is_same_model(m, model) for m in loaded)
        unloaded = []
        # text-generation-webui は1モデルのみ保持し、ロード時に自動で入れ替わる
        if req.unload_others and preset != "text-gen-webui":
            for m in loaded:
                if not _llm_is_same_model(m, model):
                    _llm_unload_instance(preset, base, key, m["id"])
                    unloaded.append(m["id"])
        if already:
            message = f"すでにロード済みです: {model}"
        else:
            if preset == "lm-studio":
                _llm_admin_request(f"{base}/api/v1/models/load", {"model": model},
                                   key=key, timeout=_LLM_LOAD_TIMEOUT)
            elif preset == "ollama":
                # プロンプトなしの generate はモデルをロードするだけで終わる
                _llm_admin_request(f"{base}/api/generate", {"model": model, "stream": False},
                                   key=key, timeout=_LLM_LOAD_TIMEOUT)
            else:
                _llm_admin_request(f"{base}/v1/internal/model/load", {"model_name": model},
                                   key=key, timeout=_LLM_LOAD_TIMEOUT)
            message = f"ロードしました: {model}"
        if unloaded:
            message += f"（アンロード: {', '.join(unloaded)}）"
    except Exception as e:
        return JSONResponse({"ok": False, "message": f"エラー: {_llm_admin_error_text(e)}"})

    # ロードしたモデルを使用モデルにする (別のモデル名を送って自動ロードが起きるのを防ぐ)
    with _settings_lock:
        settings = load_settings()
        settings["llm_model"] = model
        save_settings(settings)
    LLM_MODEL = model
    print(f"[LLM] loaded model={model!r} unloaded={unloaded}")
    return JSONResponse({"ok": True, "message": message, "model": model})


@app.post("/llm_unload")
def llm_unload(target: LlmAdminTarget | None = None):
    """現在のプリセットに応じて、ロード済みのLLMモデルをすべてアンロードする。
    target を渡すと、環境設定の画面に入力中（未保存）の接続先に対して実行する。"""
    settings = _llm_admin_settings(target)
    preset, base, key = _llm_admin_target(settings)
    model = (settings.get("llm_model") or "").strip()
    if preset not in _LLM_ADMIN_PRESETS:
        return JSONResponse({"ok": False, "message": f"{preset} はアンロードに対応していません"})

    try:
        if preset == "text-gen-webui":
            _llm_unload_instance(preset, base, key, "")
            return JSONResponse({"ok": True, "message": "モデルをアンロードしました"})
        try:
            loaded = _llm_loaded_models(preset, base, key)
        except Exception:
            # ロード状態を取得できない Ollama では、設定中のモデル名でアンロードを試みる
            if preset != "ollama" or not model:
                raise
            loaded = [{"id": model}]
        if not loaded:
            return JSONResponse({"ok": False, "message": "ロード済みモデルが見つかりません"})
        for m in loaded:
            _llm_unload_instance(preset, base, key, m["id"])
        names = ", ".join(m["id"] for m in loaded)
        return JSONResponse({"ok": True, "message": f"アンロードしました: {names}"})
    except Exception as e:
        return JSONResponse({"ok": False, "message": f"エラー: {_llm_admin_error_text(e)}"})


# ══════════════════════════════════════════════════════
#  ボイスデザイン (VoiceDesign) API
#  Irodori-TTS の gradio_app_voicedesign.py（caption入力あり）に接続する。
#  会話用TTS (tts_client) とは別のクライアント・別のロックで動かす。
#  参照音声 (ref_wavs) は常に空で送る: 生成音声を参照にした再生成は品質が落ちるため。
# ══════════════════════════════════════════════════════

VD_WORK_DIR     = "voice_design_work"    # 候補音声の一時置き場
VD_RECIPES_FILE = "voice_designs.json"   # 保存したレシピ（共通ライブラリ）
VD_EXTRA_CAPTIONS_FILE = "voice_design_captions.json"   # 保存した追加キャプション（レシピとは別）
VD_ENDPOINT     = "/_run_generation"
VD_TEXT_MAX_CHARS    = 400
VD_CAPTION_MAX_CHARS = 400
VD_RECIPE_MAX        = 200
VD_EXTRA_CAPTION_MAX = 200   # 保存できる追加キャプションの件数
_VD_SESSION_RE = re.compile(r"[0-9a-f]{32}")
_VD_FILE_RE    = re.compile(r"[0-9a-z_]{1,48}\.wav")

vd_client = None
vd_client_url = ""
vd_server = ""   # 今使っているサーバー（"tts" / "vd"）。画面を開いたときに決める
vd_generate_lock = threading.Lock()   # Gradio Client はスレッドセーフでないため排他制御
_vd_recipes_lock = threading.Lock()
_vd_extras_lock = threading.Lock()


def _vd_current_server() -> str:
    """ボイスデザインで今使うサーバー。"tts"=会話用サーバー（v5 のときだけ） / "vd"=ボイスデザイン用の接続先。"""
    if tts_api_version != "v5":
        return "vd"
    if _vd_uses_tts_server(VD_API_URL):
        return "tts"
    chosen = vd_server or load_settings().get("vd_server", "tts")
    return "vd" if chosen == "vd" else "tts"


def _vd_api_url() -> str:
    """ボイスデザインで使う接続先の URL。"""
    return TTS_API_URL if _vd_current_server() == "tts" else VD_API_URL


def _vd_fetch_info(url: str) -> dict | None:
    """接続先の API 定義を読む（Gradio Client は作らない）。つながらなければ None。"""
    try:
        with _urllib_req.urlopen(_urllib_req.Request(url.rstrip("/") + "/gradio_api/info"), timeout=3) as resp:
            info = json.loads(resp.read())
        return info if isinstance(info, dict) else None
    except Exception:
        return None


def _vd_connect_error(server: str, url: str) -> str:
    if server == "tts":
        return (f"会話用のTTSサーバーに接続できません（{url}）。"
                "Irodori-TTS v5 の gradio_app.py が起動しているか確認してください。")
    return (f"VoiceDesign用サーバーに接続できません（{url}）。"
            "VoiceDesign用のIrodori-TTS（v4系は gradio_app_voicedesign.py）が起動しているか、環境設定の接続先を確認してください。")


def _vd_check_servers() -> tuple[list, str, str]:
    """使えるサーバーを調べる。(サーバーの一覧, 使うサーバー, 使えなかった選択中のサーバー名) を返す。"""
    same = _vd_uses_tts_server(VD_API_URL)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tts_future = pool.submit(_vd_fetch_info, TTS_API_URL)
        vd_future = tts_future if same else pool.submit(_vd_fetch_info, VD_API_URL)
        tts_info, vd_info = tts_future.result(), vd_future.result()
    if tts_info is not None:
        _refresh_embedding_support()

    candidates = []
    if tts_api_version == "v5":
        candidates.append(("tts", "会話用サーバー", TTS_API_URL, tts_info))
    if not candidates or not same:
        candidates.append(("vd", "ボイスデザイン用サーバー", VD_API_URL, vd_info))
    servers = []
    for server, label, url, info in candidates:
        described = _vd_describe(info) if info is not None else {"available": False, "reason": _vd_connect_error(server, url)}
        servers.append({"id": server, "label": label, "url": url, "available": described["available"],
                        "model": described.get("model", ""), "reason": described.get("reason", "")})

    preferred = load_settings().get("vd_server", "tts")
    wanted = next((s for s in servers if s["id"] == preferred), None)
    usable = [s for s in servers if s["available"]]
    if wanted is not None and wanted["available"]:
        return servers, wanted["id"], ""
    if usable:
        return servers, usable[0]["id"], wanted["label"] if wanted is not None else ""
    return servers, (wanted or servers[0])["id"], ""


def _vd_uses_tts_server(url: str) -> bool:
    """ボイスデザインの接続先が会話用サーバーと同じか。"""
    return url.rstrip("/") == TTS_API_URL.rstrip("/")


def get_vd_client(refresh: bool = False):
    """VoiceDesign用 Gradio Client を取得する。接続先が変わった場合と refresh 指定時は作り直す。
    会話用サーバーとボイスデザイン用の接続先のうち、使うほうに接続する。接続できない場合は例外を送出する。"""
    global vd_client, vd_client_url
    url = _vd_api_url()
    if refresh or vd_client is None or vd_client_url != url:
        vd_client = None
        print(f"[VoiceDesign] Connecting to {url}...")
        vd_client = Client(url)
        vd_client_url = url
    return vd_client


def _vd_describe(info: dict) -> dict:
    """API 定義から、ボイスデザインに使えるか・モデル名・生成設定の既定値をまとめる。"""
    if _tts_profile_from_info(info) == "v5":
        params = _v5_params(info)
        if _v5_param_name(params, "voice_caption") is None:
            return {"available": False, "reason": "接続先のIrodori-TTS v5にVoice captionの入力が見つかりません。"}
        by_name = {p.get("parameter_name"): p for p in params if isinstance(p, dict)}
        mapping = (
            ("checkpoint", "checkpoint"),
            ("num_steps", "num_steps"),
            ("t_schedule_mode", "t_schedule_mode"),
            ("sway_coeff", "sway_coeff"),
            ("cfg_scale_text", "cfg_scale_text"),
            ("cfg_scale_caption", "cfg_scale_voice"),
            ("duration_scale", "duration_scale"),
        )
        defaults = {}
        for output_key, input_key in mapping:
            parameter_name = _v5_param_name(params, input_key)
            if parameter_name:
                defaults[output_key] = by_name.get(parameter_name, {}).get("parameter_default")
        return {
            "available": True,
            "model":     str(defaults.get("checkpoint") or ""),
            "defaults":  defaults,
            "supports":  sorted(defaults),
            "profile":   "v5",
        }
    params = _vd_endpoint_params(info)
    reason = _vd_unavailable_reason(params)
    if reason:
        return {"available": False, "reason": reason}
    default_keys = ("checkpoint", "num_steps", "t_schedule_mode", "sway_coeff",
                    "cfg_scale_text", "cfg_scale_caption", "duration_scale")
    return {
        "available": True,
        "model":     str(params.get("checkpoint", {}).get("parameter_default") or ""),
        "defaults":  {k: params[k].get("parameter_default") for k in default_keys if k in params},
        "supports":  sorted(k for k in default_keys if k in params),
    }


def _vd_endpoint_params(client) -> dict:
    """/_run_generation の 引数名 → 定義 の辞書を返す。Gradio Client か API 定義の辞書を受け取る。"""
    info = client if isinstance(client, dict) else getattr(client, "_info", {})
    endpoint = info.get("named_endpoints", {}).get(VD_ENDPOINT, {}) if isinstance(info, dict) else {}
    params = endpoint.get("parameters", []) if isinstance(endpoint, dict) else []
    return {p.get("parameter_name"): p for p in params if isinstance(p, dict) and p.get("parameter_name")}


def _vd_unavailable_reason(params: dict) -> str:
    """接続先が声づくりに使えない場合はその理由、使える場合は空文字を返す。"""
    if not params:
        return "接続先に音声生成のAPIが見つかりません。"
    if "caption" not in params:
        return ("接続先はcaption入力のないIrodori-TTSです。"
                "gradio_app_voicedesign.py を起動し、環境設定でそのポートを指定してください。")
    return ""


def _vd_generation_settings(src: dict) -> dict:
    """生成設定を検証して正規化する。不正な値は 400。"""
    if not isinstance(src, dict):
        raise HTTPException(400, "生成設定の形式が不正です")

    def number(key: str, default: float, low: float, high: float, cast=float):
        raw = src.get(key)
        if raw is None or raw == "":
            raw = default
        if isinstance(raw, bool):
            raise HTTPException(400, f"{key} の値が不正です")
        try:
            value = cast(raw)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{key} の値が不正です")
        if not (low <= value <= high):
            raise HTTPException(400, f"{key} は {low}〜{high} の範囲で指定してください")
        return value

    steps_raw = src.get("num_steps")
    schedule = str(src.get("t_schedule_mode") or "linear")
    if schedule not in ("linear", "sway"):
        raise HTTPException(400, "サンプリング方式は linear か sway を指定してください")
    return {
        "num_steps":         None if steps_raw in (None, "") else number("num_steps", 40, 1, 200, int),
        "t_schedule_mode":   schedule,
        "sway_coeff":        number("sway_coeff", -1.0, -1.0, 1.5),
        "cfg_scale_text":    number("cfg_scale_text", 3.0, 0.0, 10.0),
        "cfg_scale_caption": number("cfg_scale_caption", 4.0, 0.0, 10.0),
        "duration_scale":    number("duration_scale", 1.0, 0.5, 1.5),
    }


def _vd_seed(raw) -> int:
    """seed を検証する。未指定なら乱数で決める（JavaScriptで安全に扱える 31bit の範囲）。"""
    if raw is None or raw == "":
        return int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF
    if isinstance(raw, bool):
        raise HTTPException(400, "seed の値が不正です")
    try:
        seed = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(400, "seed の値が不正です")
    if not (0 <= seed <= 0x7FFFFFFF):
        raise HTTPException(400, "seed は 0〜2147483647 の範囲で指定してください")
    return seed


def _vd_wav_seconds(path: str) -> float:
    """WAVの長さ（秒）を返す。読めない場合は 0.0。"""
    try:
        with wave.open(path, "rb") as w:
            rate = w.getframerate()
            return round(w.getnframes() / rate, 2) if rate else 0.0
    except Exception:
        return 0.0


@app.get("/voice_design/status")
def voice_design_status():
    """VoiceDesign API が使えるかを返す。画面を開くたびに接続先の定義を取り直す。
    会話用サーバー（v5）とボイスデザイン用の接続先の両方を調べ、使うほうを決める。"""
    global vd_client, vd_server
    servers, active, fallback_from = _vd_check_servers()
    current = next(s for s in servers if s["id"] == active)
    result = {"server": active, "servers": servers, "fallback_from": fallback_from,
              "url": current["url"], "uses_tts_server": _vd_uses_tts_server(current["url"])}
    with vd_generate_lock:
        vd_server = active
        if not current["available"]:
            vd_client = None
            return {**result, "available": False, "reason": current["reason"]}
        try:
            described = _vd_describe(getattr(get_vd_client(refresh=True), "_info", {}))
        except Exception as e:
            vd_client = None
            print(f"[VoiceDesign] 接続に失敗しました: {e}")
            described = {"available": False, "reason": _vd_connect_error(active, current["url"])}
    return {**result, **described}


@app.post("/voice_design/server")
def voice_design_select_server(data: dict = Body(...)):
    """ボイスデザインで使うサーバーを選んで設定に保存し、選んだあとの状態を返す。"""
    server = data.get("server")
    if server not in ("tts", "vd"):
        raise HTTPException(400, "サーバーの指定が不正です")
    with _settings_lock:
        settings = load_settings()
        settings["vd_server"] = server
        save_settings(settings)
    return voice_design_status()


@app.post("/voice_design/generate")
def voice_design_generate(data: dict = Body(...)):
    """captionとセリフから候補を1本だけ生成し、一時フォルダに保存して返す。"""
    global vd_client
    text    = str(data.get("text") or "").strip()
    caption = str(data.get("caption") or "").strip()
    style_caption = str(data.get("style_caption") or "").strip()   # 話し方の説明（v5 の Style caption）
    if not text:
        raise HTTPException(400, "セリフを入力してください")
    if len(text) > VD_TEXT_MAX_CHARS:
        raise HTTPException(400, f"セリフは{VD_TEXT_MAX_CHARS}文字以内にしてください")
    if len(caption) > VD_CAPTION_MAX_CHARS or len(style_caption) > VD_CAPTION_MAX_CHARS:
        raise HTTPException(400, f"captionは{VD_CAPTION_MAX_CHARS}文字以内にしてください")
    generation = _vd_generation_settings(data)
    seed = _vd_seed(data.get("seed"))
    session_id = str(data.get("session_id") or "")
    if not _VD_SESSION_RE.fullmatch(session_id):
        session_id = uuid.uuid4().hex

    with vd_generate_lock:
        try:
            vd = get_vd_client()
        except Exception as e:
            vd_client = None
            print(f"[VoiceDesign] 接続に失敗しました: {e}")
            raise HTTPException(503, f"VoiceDesign用サーバーに接続できません（{_vd_api_url()}）")
        info = getattr(vd, "_info", {})
        is_v5 = _tts_profile_from_info(info) == "v5"
        settings = load_settings()
        terminators = str(settings.get("tts_split_chars") or "") or DEFAULT_SENTENCE_TERMINATORS
        # v4 では、v5 用のタグを読み上げないように取り除く
        prepared_text = acting.ActingSession("v5" if is_v5 else "v4", terminators).prepare(text).strip()
        if not prepared_text:
            raise HTTPException(400, "セリフを入力してください")
        if is_v5:
            params = _v5_params(info)
            if _v5_param_name(params, "voice_caption") is None:
                raise HTTPException(503, "接続先のIrodori-TTS v5にVoice captionの入力が見つかりません。")
            voice_caption, v5_style = caption, style_caption
            if v5_style and _v5_param_name(params, "style_caption") is None:
                voice_caption, v5_style = caption + style_caption, ""
            values = {
                "text": prepared_text,
                "speaker_source": "voice_caption" if voice_caption else "none",
                "voice_caption": voice_caption,
                "style_caption": v5_style,
                "ref_wavs": None,
                "ref_embed": None,
                "num_candidates": 1,
                "seed": str(seed),
                "t_schedule_mode": generation["t_schedule_mode"],
                "sway_coeff": generation["sway_coeff"],
                "cfg_scale_text": generation["cfg_scale_text"],
                "cfg_scale_voice": generation["cfg_scale_caption"],
                "duration_scale": generation["duration_scale"],
            }
            if generation["num_steps"] is not None:
                values["num_steps"] = str(generation["num_steps"])
            checkpoint = TTS_CONFIG.get("v5", {}).get("checkpoint_v5")
            if checkpoint not in (None, ""):
                values["checkpoint"] = checkpoint
            kwargs = _v5_build_kwargs(params, values)
            api_name = "/generate"
        else:
            params = _vd_endpoint_params(vd)
            reason = _vd_unavailable_reason(params)
            if reason:
                raise HTTPException(503, reason)
            steps = generation["num_steps"]
            kwargs = {
                "text":              prepared_text,
                "caption":           caption + style_caption,
                "ref_wavs":          [],          # 参照音声は使わない（直接生成のみ）
                "num_candidates":    1,
                "seed_raw":          str(seed),
                "num_steps":         "" if steps is None else str(steps),
                "t_schedule_mode":   generation["t_schedule_mode"],
                "sway_coeff":        generation["sway_coeff"],
                "cfg_scale_text":    generation["cfg_scale_text"],
                "cfg_scale_caption": generation["cfg_scale_caption"],
                "duration_scale":    generation["duration_scale"],
            }
            kwargs = {k: v for k, v in kwargs.items() if k in params}
            api_name = VD_ENDPOINT

        print(f"[VoiceDesign] generate start: seed={seed} steps={generation['num_steps']} "
              f"schedule={generation['t_schedule_mode']} text={text[:20]!r}")
        try:
            result = vd.predict(**kwargs, api_name=api_name)
        except Exception as e:
            print(f"[VoiceDesign] 生成に失敗しました: {e}")
            raise HTTPException(502, f"音声の生成に失敗しました: {str(e)[:300]}")

    res_data = result[0] if isinstance(result, (list, tuple)) and result else result
    gen_path = res_data["value"] if isinstance(res_data, dict) and "value" in res_data else res_data
    if not gen_path or not isinstance(gen_path, str) or not os.path.exists(gen_path):
        raise HTTPException(502, "音声の生成結果を受け取れませんでした")

    session_dir = os.path.join(VD_WORK_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    filename = f"cand_{seed}_{uuid.uuid4().hex[:8]}.wav"
    dest = os.path.join(session_dir, filename)
    shutil.copyfile(gen_path, dest)
    try:
        os.unlink(gen_path)
    except OSError:
        pass

    return {
        "session_id": session_id,
        "id":         filename[:-4],
        "seed":       seed,
        "seconds":    _vd_wav_seconds(dest),
        "url":        f"/voice_design/audio/{session_id}/{filename}",
        "text":       text,
        "caption":    caption,
        "style_caption": style_caption,
        "generation": generation,
    }


@app.get("/voice_design/audio/{session_id}/{filename}")
def voice_design_audio(session_id: str, filename: str):
    """一時フォルダの候補音声を返す。"""
    if not _VD_SESSION_RE.fullmatch(session_id) or not _VD_FILE_RE.fullmatch(filename):
        raise HTTPException(404)
    path = os.path.join(VD_WORK_DIR, session_id, filename)
    if not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav")


@app.post("/voice_design/unload")
def voice_design_unload():
    """VoiceDesign側のモデルをメモリから解放する（声づくり画面を閉じたときに呼ぶ）。"""
    try:
        with vd_generate_lock:
            # 会話用サーバーを使っているときは、会話のモデルまで解放しないよう何もしない
            if _vd_uses_tts_server(_vd_api_url()):
                return {"ok": True, "skipped": True}
            vd = get_vd_client()
            is_v5 = _tts_profile_from_info(getattr(vd, "_info", {})) == "v5"
            api_name = "/unload_model" if is_v5 else "/_clear_runtime_cache"
            vd.predict(api_name=api_name)
        print("[VoiceDesign] モデルをアンロードしました")
        return {"ok": True}
    except Exception as e:
        print(f"[VoiceDesign] アンロードに失敗しました: {e}")
        return {"ok": False, "message": "VoiceDesign側のモデルを解放できませんでした"}


# ── セリフのカテゴリと自動生成（接続中のLLMを使う）────────────────────────

VD_SUGGEST_SCENES = (
    "朝、目を覚ました相手に声をかける", "夜、眠る前に一日を振り返る", "雨の日に窓の外を眺めている",
    "久しぶりに会った相手と近況を話す", "買い物の帰り道に寄り道を提案する", "子どものころの思い出を語る",
    "落ち込んでいる相手を励ます", "小さな失敗を打ち明ける", "好きな食べ物について語る",
    "旅行の計画を立てている", "待ち合わせに遅れた相手を迎える", "季節の移り変わりを感じている",
    "最近はまっていることを紹介する", "大事な約束を確かめる", "散歩の途中で見つけたものを報告する",
    "明日の予定を相談する",
)
VD_SUGGEST_GREETING_SCENES = (
    "朝の挨拶", "昼に出会ったときの挨拶", "夜の挨拶", "久しぶりに会った相手への挨拶",
    "初対面の自己紹介", "帰ってきた相手を迎える", "出かける相手を見送る", "眠る前の挨拶",
)
VD_SUGGEST_EMOTION_SCENES = (
    "嬉しい知らせを聞いて喜ぶ", "思いがけないことに驚く", "褒められて照れる", "約束を忘れられて少し怒る",
    "ひとりで寂しがる", "無事を知って安心する", "あと一歩で失敗して悔しがる", "楽しみな予定にわくわくする",
)

# カテゴリ → (長さと形の指示, 場面のヒント)。画面のタブ（index.html の VD_TEXT_CATEGORIES）と同じキーにする。
VD_TEXT_CATEGORIES = {
    "greeting": ("長さは10〜25文字程度。1〜2文の短い挨拶にする", VD_SUGGEST_GREETING_SCENES),
    "daily":    ("長さは50〜70文字程度。2〜3文で、相手に話しかける日常会話にする", VD_SUGGEST_SCENES),
    "emotion":  ("長さは40〜60文字程度。1〜3文で、感情がはっきり表れる一言にする", VD_SUGGEST_EMOTION_SCENES),
    "story":    ("長さは100〜130文字程度。3〜5文で、ひと続きの独白にする", VD_SUGGEST_SCENES),
    "free":     ("長さは100〜130文字程度。3〜5文で、ひと続きの独白にする", VD_SUGGEST_SCENES),
}
VD_TEXT_DEFAULT_CATEGORY = "story"

_VD_SUGGEST_SYSTEM_PROMPT = (
    "あなたは音声合成の声をテストするためのセリフを書くライターです。"
    "指定された「声の説明」の人物が実際に言いそうなセリフを1つ書いてください。\n"
    "条件:\n"
    "- 日本語の話し言葉で、その声の雰囲気・感情・話し方がよく表れる内容にする\n"
    "- {length}\n"
    "- 「場面のヒント」を参考に、毎回違う場面・話題にする\n"
    "- 絵文字・記号・括弧・ト書き・話者名は使わない。読みが難しい漢字や英数字は避ける\n"
    "- セリフの本文だけを出力し、前置きや説明、かぎ括弧は付けない"
)


def _vd_clean_suggested_text(raw) -> str:
    """LLMの出力からセリフ本文だけを取り出す。"""
    text = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.S | re.I)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S | re.I)   # 閉じタグだけ出すモデル向け
    text = "".join(line.strip() for line in text.splitlines())
    text = re.sub(r"^(セリフ|台詞|せりふ)\s*[:：]\s*", "", text)
    text = text.strip().strip("「」『』\"'“”").strip()
    if len(text) > VD_TEXT_MAX_CHARS:
        cut = text[:VD_TEXT_MAX_CHARS]
        end = max(cut.rfind(ch) for ch in "。！？!?")
        text = cut[:end + 1] if end >= 0 else cut
    return text


@app.post("/voice_design/suggest_text")
def voice_design_suggest_text(data: dict = Body(...)):
    """captionに合うテスト用のセリフを、接続中のLLMに作らせる。category でセリフの長さと内容を変える。
    context（キャラクター設定）は任意。キャラクター編集と接続したときに使う。"""
    caption = str(data.get("caption") or "").strip()[:VD_CAPTION_MAX_CHARS]
    context = str(data.get("context") or "").strip()[:4000]
    category = str(data.get("category") or "")
    if category not in VD_TEXT_CATEGORIES:
        category = VD_TEXT_DEFAULT_CATEGORY
    length, scenes = VD_TEXT_CATEGORIES[category]
    scene = scenes[int.from_bytes(os.urandom(2), "big") % len(scenes)]
    parts = [f"声の説明:\n{caption or '指定なし（自然で聞き取りやすい声）'}"]
    if context:
        parts.append(f"キャラクター設定（口調や性格、セリフ集があれば参考にする）:\n{context}")
    parts.append(f"場面のヒント: {scene}")
    parts.append("セリフ:")
    try:
        resp = _llm_create(
            model=LLM_MODEL or "local-model",
            messages=[
                {"role": "system", "content": _VD_SUGGEST_SYSTEM_PROMPT.format(length=length)},
                {"role": "user",   "content": "\n\n".join(parts)},
            ],
            temperature=1.0,
            stream=False,
        )
        text = _vd_clean_suggested_text(resp.choices[0].message.content)
    except Exception as e:
        print(f"[VoiceDesign] セリフの自動生成に失敗しました: {e}")
        raise HTTPException(502, "LLMでセリフを生成できませんでした。LLMサーバに接続でき、モデルがロードされているか確認してください")
    if not text:
        raise HTTPException(502, "LLMから使えるセリフが返ってきませんでした。もう一度お試しください")
    return {"text": text, "scene": scene, "category": category}


# ── 会話用サーバーでの確認（候補を参照音声にして、会話と同じ設定で喋らせる）──────

VD_CONV_TEST_SEED      = 3001   # 候補どうしを聞き比べやすいよう、会話テストのseedは固定する
VD_CONV_TEXT_MAX_CHARS = 200


def _vd_candidate_path(session_id, candidate_id) -> str:
    """一時フォルダ内の候補音声のパスを返す。見つからなければ 404。"""
    session_id = str(session_id or "")
    filename = f"{candidate_id}.wav"
    if not _VD_SESSION_RE.fullmatch(session_id) or not _VD_FILE_RE.fullmatch(filename):
        raise HTTPException(404, "候補の音声が見つかりません")
    path = os.path.join(VD_WORK_DIR, session_id, filename)
    if not os.path.isfile(path):
        raise HTTPException(404, "候補の音声が見つかりません（一時ファイルが削除された可能性があります）")
    return os.path.abspath(path)


@app.get("/voice_design/conversation_status")
def voice_design_conversation_status():
    """会話用TTSサーバーが使えるかと、会話テストで使われる設定を返す。"""
    if get_tts_client() is None:
        return {"available": False, "url": TTS_API_URL,
                "reason": f"会話用のTTSサーバーに接続できません（{TTS_API_URL}）"}
    version = tts_api_version if tts_api_version in DEFAULT_TTS_CONFIG else "v2"
    config = TTS_CONFIG.get(version, {})
    steps = config.get("num_steps", "")
    return {
        "available":   True,
        "url":         TTS_API_URL,
        "api_version": version,
        "num_steps":   "" if steps is None else str(steps),
        "checkpoint":  str(config.get(f"checkpoint_{version}") or ""),
        "seed":        VD_CONV_TEST_SEED,
    }


@app.post("/voice_design/conversation_test")
def voice_design_conversation_test(data: dict = Body(...)):
    """候補の音声を参照音声にして、会話と同じ生成処理でセリフを喋らせる。"""
    reference = _vd_candidate_path(data.get("session_id"), data.get("candidate_id"))
    text = clean_for_tts(str(data.get("text") or "").strip())
    if not text:
        raise HTTPException(400, "セリフを入力してください")
    if len(text) > VD_CONV_TEXT_MAX_CHARS:
        raise HTTPException(400, f"セリフは{VD_CONV_TEXT_MAX_CHARS}文字以内にしてください")
    prepared_text = _acting_session().prepare(text)
    if not prepared_text:
        raise HTTPException(400, "セリフを入力してください")
    if get_tts_client() is None:
        raise HTTPException(503, f"会話用のTTSサーバーに接続できません（{TTS_API_URL}）")
    audio_b64 = generate_and_encode_tts(prepared_text, reference, None, seed_override=VD_CONV_TEST_SEED)
    if audio_b64 is None:
        raise HTTPException(502, "会話用サーバーでの生成に失敗しました")
    return {"audio": audio_b64, "text": text, "seed": VD_CONV_TEST_SEED}


# ── 一時フォルダの掃除 ──────────────────────────────────────────────

VD_WORK_KEEP_DAYS = 7


def _vd_cleanup_work_dir() -> int:
    """一時フォルダのうち、最後の更新から VD_WORK_KEEP_DAYS 日を過ぎたセッションを削除する。
    対象は VD_WORK_DIR 直下の、セッションIDの形をした実フォルダだけ。削除した数を返す。"""
    removed = 0
    try:
        if not os.path.isdir(VD_WORK_DIR):
            return 0
        limit = time.time() - VD_WORK_KEEP_DAYS * 86400
        for entry in os.listdir(VD_WORK_DIR):
            path = os.path.join(VD_WORK_DIR, entry)
            if not _VD_SESSION_RE.fullmatch(entry) or os.path.islink(path) or not os.path.isdir(path):
                continue
            stamps = [os.path.getmtime(path)]
            stamps += [os.path.getmtime(os.path.join(path, name)) for name in os.listdir(path)]
            if max(stamps) < limit:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
    except Exception as e:
        print(f"[VoiceDesign] 一時フォルダの掃除に失敗しました: {e}")
    if removed:
        print(f"[VoiceDesign] 古い候補音声のフォルダを{removed}件削除しました")
    return removed


# ── レシピ（パラメータ・caption・セリフ・生成設定・seed の組）────────────────

def _vd_load_recipes() -> list:
    if not os.path.exists(VD_RECIPES_FILE):
        return []
    try:
        with open(VD_RECIPES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        recipes = data.get("recipes", []) if isinstance(data, dict) else []
        return [r for r in recipes if isinstance(r, dict) and r.get("id")]
    except Exception as e:
        print(f"[VoiceDesign] レシピの読み込みに失敗しました: {e}")
        raise HTTPException(500, "レシピファイルを読み込めませんでした（voice_designs.json を確認してください）")


def _vd_write_json_atomic(path: str, payload: dict) -> None:
    """アトミック書き込み（一時ファイルに書いてからリネーム）。"""
    dir_name = os.path.dirname(os.path.abspath(path))
    prefix = os.path.splitext(os.path.basename(path))[0] + "_"
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp", prefix=prefix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _vd_save_recipes(recipes: list) -> None:
    _vd_write_json_atomic(VD_RECIPES_FILE, {"recipes": recipes})


def _vd_clean_recipe(data: dict) -> dict:
    """保存するレシピを検証して正規化する。"""
    if not isinstance(data, dict):
        raise HTTPException(400, "レシピの形式が不正です")
    name = str(data.get("name") or "").strip()
    if not 1 <= len(name) <= 60:
        raise HTTPException(400, "レシピ名は1〜60文字で入力してください")
    caption = str(data.get("caption") or "").strip()
    style_caption = str(data.get("style_caption") or "").strip()
    extra_caption = str(data.get("extra_caption") or "").strip()
    text    = str(data.get("text") or "").strip()
    if (max(len(caption), len(style_caption), len(extra_caption)) > VD_CAPTION_MAX_CHARS
            or len(text) > VD_TEXT_MAX_CHARS):
        raise HTTPException(400, "captionまたはセリフが長すぎます")
    params = data.get("params")
    if not isinstance(params, dict) or len(json.dumps(params, ensure_ascii=False)) > 4000:
        raise HTTPException(400, "パラメータの形式が不正です")
    texts_raw = data.get("texts") if isinstance(data.get("texts"), dict) else {}
    texts = {key: str(texts_raw.get(key) or "").strip()[:VD_TEXT_MAX_CHARS] for key in VD_TEXT_CATEGORIES}
    category = str(data.get("text_category") or "")
    seed_raw = data.get("seed")
    return {
        "name":           name,
        "params":         params,
        "caption":        caption,
        "style_caption":  style_caption,   # 話し方の説明（v5 で保存したときだけ入る）
        "extra_caption":  extra_caption,
        "extra_target":   "voice" if data.get("extra_target") == "voice" else "style",
        "text":           text,
        "texts":          texts,
        "text_category":  category if category in VD_TEXT_CATEGORIES else VD_TEXT_DEFAULT_CATEGORY,
        "generation":     _vd_generation_settings(data.get("generation") or {}),
        "seed":           None if seed_raw in (None, "") else _vd_seed(seed_raw),
        "model":          str(data.get("model") or "")[:200],
    }


@app.get("/voice_design/recipes")
def voice_design_recipes():
    with _vd_recipes_lock:
        recipes = _vd_load_recipes()
    recipes.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
    return {"recipes": recipes}


@app.post("/voice_design/recipes")
def voice_design_save_recipe(data: dict = Body(...)):
    """レシピを保存する。id が既存のものと一致すれば上書き、なければ新規作成。"""
    recipe = _vd_clean_recipe(data)
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    recipe_id = str(data.get("id") or "")
    with _vd_recipes_lock:
        recipes = _vd_load_recipes()
        existing = next((r for r in recipes if r.get("id") == recipe_id), None) if recipe_id else None
        if any(r.get("name") == recipe["name"] and r is not existing for r in recipes):
            raise HTTPException(409, "同じ名前のレシピがあります")
        if existing is not None:
            existing.pop("caption_edited", None)   # 旧形式の項目（追加キャプションに置き換え）
            existing.update(recipe)
            existing["updated_at"] = now
            saved = existing
        else:
            if len(recipes) >= VD_RECIPE_MAX:
                raise HTTPException(400, f"レシピは{VD_RECIPE_MAX}件まで保存できます")
            saved = {"id": uuid.uuid4().hex, **recipe, "created_at": now, "updated_at": now}
            recipes.append(saved)
        _vd_save_recipes(recipes)
    return {"recipe": saved}


@app.delete("/voice_design/recipes/{recipe_id}")
def voice_design_delete_recipe(recipe_id: str):
    with _vd_recipes_lock:
        recipes = _vd_load_recipes()
        remaining = [r for r in recipes if r.get("id") != recipe_id]
        if len(remaining) == len(recipes):
            raise HTTPException(404, "レシピが見つかりません")
        _vd_save_recipes(remaining)
    return {"ok": True}


# ── 追加キャプション（レシピとは別に保存し、呼び出せるようにする）─────────────

def _vd_load_extra_captions() -> list:
    if not os.path.exists(VD_EXTRA_CAPTIONS_FILE):
        return []
    try:
        with open(VD_EXTRA_CAPTIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("items", []) if isinstance(data, dict) else []
        return [x for x in items if isinstance(x, dict) and x.get("id") and isinstance(x.get("text"), str)]
    except Exception as e:
        print(f"[VoiceDesign] 追加キャプションの読み込みに失敗しました: {e}")
        raise HTTPException(500, "追加キャプションを読み込めませんでした（voice_design_captions.json を確認してください）")


@app.get("/voice_design/extra_captions")
def voice_design_extra_captions():
    with _vd_extras_lock:
        items = _vd_load_extra_captions()
    items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
    return {"items": items}


@app.post("/voice_design/extra_captions")
def voice_design_save_extra_caption(data: dict = Body(...)):
    """追加キャプションを保存する。同じ本文がすでにあれば、更新日時だけ新しくする。"""
    text = str(data.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "追加キャプションが空です")
    if len(text) > VD_CAPTION_MAX_CHARS:
        raise HTTPException(400, f"追加キャプションは{VD_CAPTION_MAX_CHARS}文字以内にしてください")
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    with _vd_extras_lock:
        items = _vd_load_extra_captions()
        saved = next((x for x in items if x.get("text") == text), None)
        if saved is not None:
            saved["updated_at"] = now
        else:
            if len(items) >= VD_EXTRA_CAPTION_MAX:
                raise HTTPException(400, f"追加キャプションは{VD_EXTRA_CAPTION_MAX}件まで保存できます")
            saved = {"id": uuid.uuid4().hex, "text": text, "created_at": now, "updated_at": now}
            items.append(saved)
        _vd_write_json_atomic(VD_EXTRA_CAPTIONS_FILE, {"items": items})
    return {"item": saved}


@app.delete("/voice_design/extra_captions/{item_id}")
def voice_design_delete_extra_caption(item_id: str):
    with _vd_extras_lock:
        items = _vd_load_extra_captions()
        remaining = [x for x in items if x.get("id") != item_id]
        if len(remaining) == len(items):
            raise HTTPException(404, "追加キャプションが見つかりません")
        _vd_write_json_atomic(VD_EXTRA_CAPTIONS_FILE, {"items": remaining})
    return {"ok": True}


# ══════════════════════════════════════════════════════
#  キャラクター作成 / 複製 / 編集 API
#  形式: characters/<name>/ フォルダにtxt/wav/画像を格納
# ══════════════════════════════════════════════════════

from fastapi import UploadFile, File, Form
from typing import Optional

def _safe_char_name(name: str) -> str:
    """フォルダ名として安全な文字列に変換"""
    name = re.sub(r'[\\/:*?"<>|]', '_', name).strip()
    if not name:
        raise ValueError("キャラクター名が空です")
    return name

@app.post("/characters/create")
async def create_character(
    name: str = Form(...),
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None),
    voice: Optional[UploadFile] = File(None),
    embedding: Optional[UploadFile] = File(None),
    relationship_enabled: str = Form("false"),   # "true"=関係性の変化を有効化
    sanitize_enabled: str = Form("true"),        # "true"=プロンプトのサニタイズを適用
    profile_user_address: str = Form(""),        # 重要設定: ユーザーの呼び方
    profile_first_person: str = Form(""),        # 重要設定: 一人称
    profile_tone: str = Form(""),                # 重要設定: 口調・語尾
):
    """新規キャラクターをサブフォルダ形式で作成する"""
    safe_name = _safe_char_name(name)
    char_dir = os.path.join(CHAR_DIR, safe_name)
    if os.path.exists(char_dir):
        raise HTTPException(400, f"キャラクター '{safe_name}' は既に存在します")
    os.makedirs(char_dir, exist_ok=True)

    # プロンプトファイル
    txt_path = os.path.join(char_dir, safe_name + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(prompt)

    # 画像ファイル
    if image and image.filename:
        ext = Path(image.filename).suffix.lower()
        if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
            ext = ".png"
        img_path = os.path.join(char_dir, safe_name + ext)
        with open(img_path, "wb") as f:
            f.write(await image.read())

    # 音声ファイル
    if voice and voice.filename:
        wav_path = os.path.join(char_dir, safe_name + ".wav")
        with open(wav_path, "wb") as f:
            f.write(await voice.read())

    # Speaker Embedding
    if embedding and embedding.filename:
        emb_path = os.path.join(char_dir, safe_name + ".speaker.safetensors")
        with open(emb_path, "wb") as f:
            f.write(await embedding.read())

    set_relationship_enabled(safe_name, relationship_enabled.lower() == "true")
    set_sanitize_enabled(safe_name, sanitize_enabled.lower() == "true")
    _save_char_profile_fields(
        os.path.join(char_dir, safe_name + ".prompt.json"),
        {"user_address": profile_user_address,
         "first_person": profile_first_person,
         "tone": profile_tone},
    )

    return JSONResponse({"status": "ok", "name": safe_name})


@app.post("/characters/{idx}/duplicate")
async def duplicate_character(
    idx: int,
    name: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    voice: Optional[UploadFile] = File(None),
    embedding: Optional[UploadFile] = File(None),
    copy_voice: str = Form("true"),       # "false" = 複製しない（ファイルを削除）
    copy_embedding: str = Form("true"),   # "false" = 複製しない（ファイルを削除）
    relationship_enabled: str = Form("false"),   # "true"=関係性の変化を有効化
    sanitize_enabled: str = Form("true"),        # "true"=プロンプトのサニタイズを適用
    profile_user_address: str = Form(""),        # 重要設定: ユーザーの呼び方
    profile_first_person: str = Form(""),        # 重要設定: 一人称
    profile_tone: str = Form(""),                # 重要設定: 口調・語尾
):
    """既存キャラクターを複製する。name/prompt/image/voice が指定された場合はその値を使う。"""
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404, "キャラクターが見つかりません")

    char = state.chars[idx]
    src_dir = os.path.dirname(char["prompt"])
    base_name = _safe_char_name(char["name"].replace(" (音声なし)", ""))

    # 新しいフォルダ名を決定
    if name:
        new_name = _safe_char_name(name)
        if os.path.exists(os.path.join(CHAR_DIR, new_name)):
            raise HTTPException(400, f"キャラクター '{new_name}' は既に存在します")
    else:
        new_name = base_name + "_copy"
        counter = 2
        while os.path.exists(os.path.join(CHAR_DIR, new_name)):
            new_name = f"{base_name}_copy{counter}"
            counter += 1

    dest_dir = os.path.join(CHAR_DIR, new_name)
    source_dedicated_paths = {}
    for profile, path in (char.get("embedding_paths") or {}).items():
        if profile not in ("v4", "v5") or not path or not os.path.isfile(path):
            continue
        if os.path.normcase(os.path.abspath(os.path.dirname(path))) == os.path.normcase(os.path.abspath(src_dir)):
            source_dedicated_paths[profile] = path
    source_dedicated_names = {
        os.path.basename(path).lower(): f"{new_name}.{profile}.speaker.safetensors"
        for profile, path in source_dedicated_paths.items()
    }

    # ソースフォルダをコピーしてファイル名を新名に揃える
    if os.path.isdir(src_dir) and src_dir != CHAR_DIR:
        shutil.copytree(src_dir, dest_dir)
        for fname in os.listdir(dest_dir):
            fpath = os.path.join(dest_dir, fname)
            stem = Path(fname).stem
            ext  = Path(fname).suffix
            if stem == base_name and ext in [".txt", ".wav", ".mp3"] + IMAGE_EXTS:
                os.rename(fpath, os.path.join(dest_dir, new_name + ext))
            # <base>.speaker.safetensors → <new_name>.speaker.safetensors
            elif stem == base_name + ".speaker" and ext == ".safetensors":
                os.rename(fpath, os.path.join(dest_dir, new_name + ".speaker.safetensors"))
            elif fname.lower() in source_dedicated_names:
                os.rename(fpath, os.path.join(dest_dir, source_dedicated_names[fname.lower()]))
            # <base>.prompt.json → <new_name>.prompt.json
            elif stem == base_name + ".prompt" and ext == ".json":
                os.rename(fpath, os.path.join(dest_dir, new_name + ".prompt.json"))
    else:
        os.makedirs(dest_dir, exist_ok=True)
        for ext in [".txt", ".wav", ".mp3"] + IMAGE_EXTS:
            src = os.path.join(CHAR_DIR, base_name + ext)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dest_dir, new_name + ext))
        # Speaker Embedding もコピー
        src_emb = os.path.join(CHAR_DIR, base_name + ".speaker.safetensors")
        if os.path.exists(src_emb):
            shutil.copy2(src_emb, os.path.join(dest_dir, new_name + ".speaker.safetensors"))
        for profile, src_emb in source_dedicated_paths.items():
            shutil.copy2(src_emb, os.path.join(dest_dir, f"{new_name}.{profile}.speaker.safetensors"))
        # プロファイル (.prompt.json) もコピー
        src_profile = os.path.join(CHAR_DIR, base_name + ".prompt.json")
        if os.path.exists(src_profile):
            shutil.copy2(src_profile, os.path.join(dest_dir, new_name + ".prompt.json"))

    # プロンプトを上書き
    txt_path = os.path.join(dest_dir, new_name + ".txt")
    if prompt is not None:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(prompt)

    # 画像を上書き
    if image and image.filename:
        for ext in IMAGE_EXTS:
            old = os.path.join(dest_dir, new_name + ext)
            if os.path.exists(old):
                os.remove(old)
        ext = Path(image.filename).suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".png"
        with open(os.path.join(dest_dir, new_name + ext), "wb") as f:
            f.write(await image.read())

    # 音声を上書き（新ファイルあり）または削除（copy_voice=false）
    if voice and voice.filename:
        old_wav = os.path.join(dest_dir, new_name + ".wav")
        if os.path.exists(old_wav):
            os.remove(old_wav)
        with open(os.path.join(dest_dir, new_name + ".wav"), "wb") as f:
            f.write(await voice.read())
    elif copy_voice.lower() == "false":
        for ext in [".wav", ".mp3"]:
            p = os.path.join(dest_dir, new_name + ext)
            if os.path.exists(p):
                os.remove(p)

    # Speaker Embedding を上書き（新ファイルあり）または削除（copy_embedding=false）
    if embedding and embedding.filename:
        old_emb = os.path.join(dest_dir, new_name + ".speaker.safetensors")
        if os.path.exists(old_emb):
            os.remove(old_emb)
        for profile in ("v4", "v5"):
            dedicated = os.path.join(dest_dir, f"{new_name}.{profile}.speaker.safetensors")
            if os.path.exists(dedicated):
                os.remove(dedicated)
        with open(old_emb, "wb") as f:
            f.write(await embedding.read())
    elif copy_embedding.lower() == "false":
        for p in (
            os.path.join(dest_dir, new_name + ".speaker.safetensors"),
            *(os.path.join(dest_dir, f"{new_name}.{profile}.speaker.safetensors") for profile in ("v4", "v5")),
        ):
            if os.path.exists(p):
                os.remove(p)

    # 記憶は複製しない (新しいキャラとして白紙から始める)。設定フラグのみ保存
    set_relationship_enabled(new_name, relationship_enabled.lower() == "true")
    set_sanitize_enabled(new_name, sanitize_enabled.lower() == "true")
    _save_char_profile_fields(
        os.path.join(dest_dir, new_name + ".prompt.json"),
        {"user_address": profile_user_address,
         "first_person": profile_first_person,
         "tone": profile_tone},
    )

    return JSONResponse({"status": "ok", "name": new_name})


@app.get("/characters/{idx}/info")
def get_character_info(idx: int):
    """キャラクター情報（名前・プロンプト内容）を返す"""
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404)
    char = state.chars[idx]
    prompt_text = ""
    try:
        with open(char["prompt"], "r", encoding="utf-8") as f:
            prompt_text = f.read()
    except Exception:
        pass
    voice_profile = tts_api_version if tts_api_version in VOICE_SOURCE_PROFILES else "v2"
    voice_source = _voice_source(char, voice_profile)
    return JSONResponse({
        "name":           char["name"].replace(" (音声なし)", ""),
        "prompt":         prompt_text,
        "has_voice":      char["has_voice"],
        "has_image":      char["image_path"] is not None,
        "has_mp3":        char.get("has_mp3", False),
        "char_format":    char.get("char_format", "subfolder"),
        "voice_file":     os.path.basename(char["voice_path"]) if char.get("voice_path") else None,
        "folder":         os.path.basename(os.path.dirname(char["prompt"])),
        "has_embedding":  char.get("has_embedding", False),
        "embedding_file": os.path.basename(char["embedding_path"]) if char.get("embedding_path") else None,
        "voice_source": {
            "profile": voice_profile,
            "supports_embedding": bool(tts_supports_embedding),
            "mode": voice_source["mode"],
            "source": voice_source["source"],
            "options": _voice_source_options(char, voice_profile),
        },
        "relationship_enabled": bool(load_memory(char["name"]).get("relationship_enabled", False)),
        "sanitize_enabled":     load_memory(char["name"]).get("sanitize_enabled", True) is not False,
        "profile":              (_load_char_profile(char).get("profile") or {}),
        "tuneup_status":        _tuneup_status(char),
    })


def _tuneup_char_for_index(idx: int) -> dict:
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404)
    return state.chars[idx]


def _tuneup_template_text(char: dict) -> str:
    try:
        with open(char["prompt"], "r", encoding="utf-8") as f:
            source_text = f.read()
    except Exception as e:
        print(f"[整形] 元のキャラクター定義 {char.get('prompt')} の読み込みに失敗しました: {e}")
        raise HTTPException(500, "元のキャラクター定義を読み込めませんでした")
    return TUNEUP_TEMPLATE + "\n" + source_text


@app.get("/characters/{idx}/tuneup_template")
def get_tuneup_template(idx: int):
    char = _tuneup_char_for_index(idx)
    return {"text": _tuneup_template_text(char)}


@app.post("/characters/{idx}/tuneup_run")
def run_tuneup(idx: int):
    char = _tuneup_char_for_index(idx)
    tuneup_text = _tuneup_template_text(char)

    def events():
        try:
            for delta in _llm_stream_text(
                model=LLM_MODEL or "local-model",
                messages=[{"role": "user", "content": tuneup_text}],
                temperature=0.2,
            ):
                yield f"data: {json.dumps({'token': delta}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"
        except Exception as e:
            print(f"[整形] LLM実行に失敗しました: {e}")
            yield f"data: {json.dumps({'error': 'ローカルLLMでの整形に失敗しました'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/characters/{idx}/tuneup_save")
async def save_tuneup(idx: int, request: Request):
    char = _tuneup_char_for_index(idx)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "リクエスト形式が不正です")
    if not isinstance(body, dict):
        raise HTTPException(400, "リクエスト形式が不正です")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(400, "整形後のプロンプトを入力してください")

    try:
        source_hash = _char_prompt_source_hash(char)
    except Exception as e:
        print(f"[整形] 元のキャラクター定義 {char.get('prompt')} の読み込みに失敗しました: {e}")
        raise HTTPException(500, "元のキャラクター定義を読み込めませんでした")

    path = _profile_json_default_path(char)
    data = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                data = existing
        except Exception as e:
            print(f"[整形] {path} の読み込みに失敗しました: {e}")

    incoming_profile = body.get("profile")
    if not isinstance(incoming_profile, dict):
        incoming_profile = {}
    profile = {}
    for key in PROFILE_FIELDS:
        value = str(incoming_profile.get(key, "") or "").strip()
        if value:
            profile[key] = value

    data["version"] = 1
    if profile:
        data["profile"] = profile
    else:
        data.pop("profile", None)
    data["prompt"] = prompt
    data["source_hash"] = source_hash
    try:
        _write_char_profile_json_atomic(path, data)
    except Exception as e:
        print(f"[整形] {path} の保存に失敗しました: {e}")
        raise HTTPException(500, "整形結果を保存できませんでした")
    return {"status": "ok", "tuneup_status": "ok", "profile": profile}


@app.post("/characters/{idx}/tuneup_delete")
def delete_tuneup(idx: int):
    char = _tuneup_char_for_index(idx)
    path = _profile_json_default_path(char)
    if os.path.exists(path):
        data = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                data = existing
        except Exception as e:
            print(f"[整形] {path} の読み込みに失敗しました: {e}")
        data.pop("prompt", None)
        data.pop("source_hash", None)
        try:
            if not any(key != "version" for key in data):
                os.remove(path)
            else:
                _write_char_profile_json_atomic(path, data)
        except Exception as e:
            print(f"[整形] {path} の削除に失敗しました: {e}")
            raise HTTPException(500, "チューンアップ済みプロンプトを削除できませんでした")
    return {"status": "ok", "tuneup_status": "none"}


@app.post("/characters/{idx}/convert_mp3")
async def convert_char_mp3_to_wav(idx: int):
    """キャラクターの .mp3 リファレンス音声を ffmpeg で .wav に変換する（上書き）。"""
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404, "キャラクターが見つかりません")

    char = state.chars[idx]

    if char.get("char_format") == "zip":
        raise HTTPException(400, "zip形式のキャラクターは変換できません")

    mp3_path = char.get("mp3_path")
    if not mp3_path or not os.path.exists(mp3_path):
        raise HTTPException(400, "MP3ファイルが見つかりません")

    settings   = load_settings()
    ffmpeg_cmd = get_ffmpeg_cmd(settings)
    if not ffmpeg_cmd:
        raise HTTPException(400, "ffmpegが利用できません")

    char_dir = os.path.dirname(char["prompt"])
    stem     = Path(char["prompt"]).stem
    wav_path = os.path.join(char_dir, stem + ".wav")

    try:
        subprocess.run(
            [ffmpeg_cmd, "-y", "-i", mp3_path, wav_path],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        raise HTTPException(500, f"ffmpeg変換失敗: {e.stderr.decode(errors='replace')}")

    state.chars = get_dynamic_characters()
    return JSONResponse({"status": "ok", "wav_path": wav_path})


@app.post("/characters/{idx}/edit")
async def edit_character(
    idx: int,
    name: str = Form(...),
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None),
    voice: Optional[UploadFile] = File(None),
    embedding: Optional[UploadFile] = File(None),
    voice_source_profile: str = Form(""),
    voice_source_mode: str = Form(""),
    relationship_enabled: str = Form("false"),   # "true"=関係性の変化を有効化
    sanitize_enabled: str = Form("true"),        # "true"=プロンプトのサニタイズを適用
    profile_user_address: str = Form(""),        # 重要設定: ユーザーの呼び方
    profile_first_person: str = Form(""),        # 重要設定: 一人称
    profile_tone: str = Form(""),                # 重要設定: 口調・語尾
):
    """既存キャラクターの名前・プロンプト・画像・音声・Embeddingを更新する"""
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404)

    if voice_source_profile and voice_source_mode:
        if voice_source_profile not in VOICE_SOURCE_PROFILES or voice_source_mode not in VOICE_SOURCE_MODES:
            raise HTTPException(400, "声の指定が不正です")

    char = state.chars[idx]
    old_name = char["name"].replace(" (音声なし)", "")
    safe_name = _safe_char_name(name)
    char_dir = os.path.dirname(char["prompt"])

    # プロンプト更新
    with open(char["prompt"], "w", encoding="utf-8") as f:
        f.write(prompt)

    # 画像更新
    if image and image.filename:
        # 旧画像を削除
        if char["image_path"] and os.path.exists(char["image_path"]):
            os.remove(char["image_path"])
        ext = Path(image.filename).suffix.lower()
        if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
            ext = ".png"
        img_path = os.path.join(char_dir, Path(char["prompt"]).stem + ext)
        with open(img_path, "wb") as f:
            f.write(await image.read())

    # 音声更新
    if voice and voice.filename:
        old_wav = char.get("voice_path")
        if old_wav and os.path.exists(old_wav):
            os.remove(old_wav)
        wav_path = os.path.join(char_dir, Path(char["prompt"]).stem + ".wav")
        with open(wav_path, "wb") as f:
            f.write(await voice.read())

    # Speaker Embedding 更新
    if embedding and embedding.filename:
        old_emb = char.get("embedding_path")
        if old_emb and os.path.exists(old_emb):
            os.remove(old_emb)
        emb_path = os.path.join(char_dir, Path(char["prompt"]).stem + ".speaker.safetensors")
        with open(emb_path, "wb") as f:
            f.write(await embedding.read())

    set_relationship_enabled(char["name"], relationship_enabled.lower() == "true")
    set_sanitize_enabled(char["name"], sanitize_enabled.lower() == "true")
    _save_char_profile_fields(
        _profile_json_default_path(char),
        {"user_address": profile_user_address,
         "first_person": profile_first_person,
         "tone": profile_tone},
    )
    if voice_source_profile and voice_source_mode:
        _set_voice_source_mode(char["name"], voice_source_profile, voice_source_mode)

    return JSONResponse({"status": "ok"})


# ══════════════════════════════════════════════════════
#  記憶 API
# ══════════════════════════════════════════════════════

def _memory_char_name(idx: int) -> str:
    state.chars = get_dynamic_characters()
    if idx < 0 or idx >= len(state.chars):
        raise HTTPException(404, "キャラクターが見つかりません")
    return state.chars[idx]["name"]


def _memory_response(char_name: str) -> dict:
    mem = load_memory(char_name)
    stage, hint = relationship_stage(int(mem.get("affinity", 10)))
    key = _memory_key(char_name)
    is_selected = bool(state.selected) and _memory_key(state.selected["name"]) == key
    return {
        **mem,
        "stage":         stage,
        "stage_hint":    hint,
        "updating":      key in _memory_updating,
        "pending_turns": state.mem_user_turns if is_selected else 0,
    }


class MemoryUpdateRequest(BaseModel):
    user_facts:           Optional[list] = None
    episodes:             Optional[list] = None
    promises:             Optional[list] = None
    affinity:             Optional[int]  = None
    relationship_note:    Optional[str]  = None
    relationship_enabled: Optional[bool] = None


@app.post("/memory/flush")
def memory_flush():
    """保留中の会話を今すぐ記憶に反映する (画面を閉じる時・手動更新)"""
    started = _schedule_memory_update()
    return JSONResponse({"status": "scheduled" if started else "nothing"})


@app.get("/memory/{idx}")
def get_memory(idx: int):
    return JSONResponse(_memory_response(_memory_char_name(idx)))


@app.post("/memory/{idx}")
def post_memory(idx: int, req: MemoryUpdateRequest):
    name = _memory_char_name(idx)
    mem  = load_memory(name)
    if req.user_facts is not None:
        mem["user_facts"] = _as_str_list(req.user_facts)[-MEMORY_MAX_FACTS:]
    if req.promises is not None:
        mem["promises"] = _as_str_list(req.promises)[-MEMORY_MAX_PROMISES:]
    if req.episodes is not None:
        eps = []
        for ep in req.episodes:
            if isinstance(ep, dict) and str(ep.get("summary", "")).strip():
                eps.append({"date": str(ep.get("date", ""))[:10], "summary": str(ep["summary"]).strip()})
        mem["episodes"] = eps[-MEMORY_MAX_EPISODES:]
    if req.affinity is not None:
        mem["affinity"] = max(0, min(100, int(req.affinity)))
    if req.relationship_note is not None:
        mem["relationship_note"] = req.relationship_note.strip()[:200]
    if req.relationship_enabled is not None:
        mem["relationship_enabled"] = bool(req.relationship_enabled)
    save_memory(name, mem)
    return JSONResponse(_memory_response(name))


@app.delete("/memory/{idx}")
def delete_memory_api(idx: int):
    """記憶をリセットする (関係性の変化の有効/無効フラグは保持)"""
    name = _memory_char_name(idx)
    reset_memory(name)
    if state.selected and _memory_key(state.selected["name"]) == _memory_key(name):
        state.mem_pending    = []
        state.mem_user_turns = 0
        state.session_ctx    = {}
    return JSONResponse({"status": "ok"})


# ══════════════════════════════════════════════════════
#  会話ログ管理
# ══════════════════════════════════════════════════════

import random, string as _string

_log_session: dict = {"path": None, "char_name": None, "session_id": None}


def _make_session_id() -> str:
    return ''.join(random.choices(_string.ascii_lowercase + _string.digits, k=6))


def _log_filename(char_name: str, session_id: str) -> str:
    from datetime import datetime as _dt
    date_str  = _dt.now().strftime("%y-%m-%d")
    safe_name = re.sub(r'[\\/:*?"<>|\s]', '_', char_name)
    return f"{date_str}-{safe_name}-{session_id}.log"


def _log_header(char_name: str, session_id: str, started: str) -> str:
    return (
        f"# BridgeTTS 会話ログ\n"
        f"# Character: {char_name}\n"
        f"# Session: {session_id}\n"
        f"# Started: {started}\n"
        f"\n---\n\n"
    )


def _parse_log_file(content: str) -> dict:
    """ログファイルを解析してキャラ名とメッセージリストを返す"""
    import re as _re
    char_name = ""
    messages: list[dict] = []

    lines = content.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.strip() == "---":
            body_start = i + 1
            break
        if line.startswith("# Character:"):
            char_name = line[len("# Character:"):].strip()

    body = "\n".join(lines[body_start:])
    pattern = _re.compile(
        r'\[(USER|ASSISTANT) (\d{2}:\d{2}:\d{2})\]\n(.*?)(?=\n\[(?:USER|ASSISTANT) \d{2}:\d{2}:\d{2}\]|\Z)',
        _re.DOTALL,
    )
    for m in pattern.finditer(body):
        text = m.group(3).strip()
        if text:
            messages.append({
                "role": m.group(1).lower(),   # "user" | "assistant"
                "time": m.group(2),
                "text": text,
            })

    return {"char_name": char_name, "messages": messages}


class LogStartRequest(BaseModel):
    char_name: str

class LogAppendRequest(BaseModel):
    session_id: Optional[str] = None  # 現在は無視 (グローバルセッション使用)
    role: str                          # "user" | "assistant"
    text: str

class LogRewriteRequest(BaseModel):
    messages: list  # [{role: str, text: str, time: str}]

class LogSaveRequest(BaseModel):
    session_id: Optional[str] = None  # 現在は無視
    filename:   str = ""
    directory:  str = OUTPUT_DIR

class LogLoadRequest(BaseModel):
    filepath: str


@app.post("/log/start")
def log_start(req: LogStartRequest):
    """新しい会話セッションを開始し log/ にログファイルを作成する"""
    from datetime import datetime as _dt
    os.makedirs(LOG_DIR, exist_ok=True)
    session_id = _make_session_id()
    filename   = _log_filename(req.char_name, session_id)
    path       = os.path.join(LOG_DIR, filename)
    started    = _dt.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_log_header(req.char_name, session_id, started))
    _log_session["path"]       = path
    _log_session["char_name"]  = req.char_name
    _log_session["session_id"] = session_id
    return JSONResponse({"session_id": session_id, "filename": filename})


@app.post("/log/append")
def log_append(req: LogAppendRequest):
    """現在のセッションログに1件のメッセージを追記する"""
    from datetime import datetime as _dt
    if not _log_session["path"]:
        raise HTTPException(400, "ログセッションが開始されていません")
    role_tag = "USER" if req.role == "user" else "ASSISTANT"
    time_str = _dt.now().strftime("%H:%M:%S")
    entry = f"[{role_tag} {time_str}]\n{req.text}\n\n"
    with open(_log_session["path"], "a", encoding="utf-8") as f:
        f.write(entry)
    return JSONResponse({"status": "ok"})


@app.post("/log/rewrite")
def log_rewrite(req: LogRewriteRequest):
    """現在のセッションログを messages の全内容で上書き再生成する"""
    if not _log_session["path"] or not os.path.exists(_log_session["path"]):
        raise HTTPException(400, "アクティブなセッションがありません")
    # ヘッダー部分を既存ファイルから取得 (最初の [USER/ASSISTANT] 行の手前まで)
    with open(_log_session["path"], "r", encoding="utf-8") as f:
        content = f.read()
    sep = content.find("\n[")
    header = content[:sep + 1] if sep != -1 else content
    # メッセージ部分を再生成して上書き
    with open(_log_session["path"], "w", encoding="utf-8") as f:
        f.write(header)
        for msg in req.messages:
            role_tag = "USER" if msg.get("role") == "user" else "ASSISTANT"
            time_str = msg.get("time", "??:??:??")
            f.write(f"[{role_tag} {time_str}]\n{msg['text']}\n\n")
    return JSONResponse({"status": "ok"})


@app.post("/log/save")
def log_save(req: LogSaveRequest):
    """現在のセッションログを指定ディレクトリ（デフォルト: output/）にコピー保存する"""
    if not _log_session["path"] or not os.path.exists(_log_session["path"]):
        raise HTTPException(400, "保存できるログがありません")
    save_dir = req.directory or OUTPUT_DIR
    if ".." in save_dir:
        raise HTTPException(400, "不正なパスです")
    os.makedirs(save_dir, exist_ok=True)
    filename = (req.filename or "").strip() or os.path.basename(_log_session["path"])
    if not filename.endswith(".log"):
        filename += ".log"
    dest = os.path.join(save_dir, filename)
    shutil.copy2(_log_session["path"], dest)
    return JSONResponse({"status": "ok", "filename": filename, "path": dest})


@app.post("/log/load")
def log_load(req: LogLoadRequest):
    """指定ログファイルを解析してキャラ名とメッセージリストを返す。
    filepath (絶対・相対どちらでも可) で指定する。"""
    path = req.filepath if req.filepath else None
    if not path:
        raise HTTPException(400, "filepath が指定されていません")
    if os.fspath(path).lower().endswith(".game.json"):
        raise HTTPException(400, "ゲームの閲覧用記録は会話の復元には使えません")
    if not os.path.exists(path):
        raise HTTPException(404, "ログファイルが見つかりません")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return JSONResponse(_parse_log_file(content))


@app.get("/log/files")
def log_files(directory: str = OUTPUT_DIR):
    """指定ディレクトリ（デフォルト: output/）の .log ファイル一覧を返す（更新日時降順）"""
    from datetime import datetime as _dt
    result = []
    if os.path.exists(directory):
        for fname in os.listdir(directory):
            if fname.endswith(".log"):
                fpath = os.path.join(directory, fname)
                stat  = os.stat(fpath)
                result.append({
                    "filename": fname,
                    "path":     fpath,
                    "modified": _dt.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "size":     stat.st_size,
                })
    result.sort(key=lambda x: x["modified"], reverse=True)
    return JSONResponse({"files": result})
