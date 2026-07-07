"""
Voice Controller Module — Speech Recognition for Hands-Free Control
"""

from typing import Any

import speech_recognition as sr
import config


class VoiceController:
    """Listens for voice commands and maps them to application actions."""

    def __init__(self):
        self.recognizer: Any = sr.Recognizer()
        self.recognizer.pause_threshold = 0.8
        self.enabled = config.VOICE_CONTROL_ENABLED

    def listen(self) -> str | None:
        """
        Listen for a single voice command from the microphone.

        Returns:
            Command string ('start' | 'pause' | 'resume' | 'stop') or None
        """
        if not self.enabled:
            return None

        with sr.Microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = self.recognizer.listen(
                    source,
                    timeout=config.VOICE_TIMEOUT,
                    phrase_time_limit=config.VOICE_PHRASE_LIMIT,
                )
                text = self.recognizer.recognize_google(audio).lower()
                return self._parse_command(text)
            except (sr.WaitTimeoutError, sr.UnknownValueError, sr.RequestError):
                return None

    def _parse_command(self, text: str) -> str | None:
        """Map raw transcription to a canonical command."""
        for command, triggers in config.VOICE_COMMANDS.items():
            if any(trigger in text for trigger in triggers):
                return command
        return None
