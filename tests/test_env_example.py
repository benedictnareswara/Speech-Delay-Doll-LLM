"""Keeps .env.example in step with settings.py: same variables, same defaults."""

import re
from dataclasses import fields
from pathlib import Path

from speechllm_core import settings as settings_module
from speechllm_core.settings import Settings

ROOT = Path(__file__).resolve().parents[1]

# Documented there for convenience, but read by huggingface-hub.
NOT_OURS = {"HF_HOME", "HF_HUB_OFFLINE"}


def documented() -> dict[str, str]:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    found = dict(re.findall(r"^# ([A-Z][A-Z_]+)=(.*)$", text, flags=re.M))
    return {key: value for key, value in found.items() if key not in NOT_OURS}


def test_every_setting_is_documented():
    source = Path(settings_module.__file__).read_text(encoding="utf-8")
    read = re.findall(r'_env_(?:str|int|float|path)\(\s*"([A-Z_]+)"', source)
    assert set(documented()) == set(read)


def test_documented_values_are_the_defaults(monkeypatch):
    for key in documented():
        monkeypatch.delenv(key, raising=False)
    defaults = Settings()
    for key, value in documented().items():
        monkeypatch.setenv(key, value)
    example = Settings()
    for f in fields(Settings):
        value = getattr(example, f.name)
        if isinstance(value, Path):
            value = settings_module.REPO_ROOT / value
        assert value == getattr(defaults, f.name), f.name


def test_device_env_values_lose_their_quotes_as_under_systemd(tmp_path, monkeypatch):
    env = tmp_path / "device.env"
    env.write_text('AUDIO_INPUT_DEVICE="USB PnP Sound"\n')
    monkeypatch.setattr(settings_module, "DEVICE_ENV_FILE", env)
    monkeypatch.setenv("AUDIO_INPUT_DEVICE", "x")  # so that monkeypatch restores it
    monkeypatch.delenv("AUDIO_INPUT_DEVICE")
    settings_module._load_device_env()
    assert Settings().audio_input_device == "USB PnP Sound"
