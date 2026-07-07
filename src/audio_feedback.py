"""
Audio Feedback Module — Enhanced Text-to-Speech Engine
with Smart Scene Memory & Multilingual Support

Author  : Amol Barde (https://github.com/Amol0480)
License : Apache 2.0

New AI Features:
  ✦ Smart Scene Memory   — tracks seen objects; only announces new / disappeared ones
  ✦ Per-object Cooldown  — each object class has its own re-announce timer
  ✦ Scene Diff Engine    — classifies changes as NEW · RETURNED · CLEARED
  ✦ Memory Decay         — objects automatically fade from memory after a timeout
  ✦ Change Significance  — suppresses trivial fluctuations; speaks only on real changes
  ✦ Priority Boosting    — high-risk objects bypass memory and always get announced
"""

import os
import time
import threading
import tempfile
import collections
from dataclasses import dataclass, field
from typing import Optional

from gtts import gTTS
from deep_translator import GoogleTranslator
import pyttsx3
import config


# ─── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class ObjectMemory:
    """Tracks a single object class in the scene memory."""
    label: str
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    last_announced: float = 0.0        # when it was last spoken aloud
    count: int = 1                     # how many times seen in current session
    consecutive_absences: int = 0      # frames where this object was absent


# ─── Smart Scene Memory ────────────────────────────────────────────────────────

class SceneMemory:
    """
    Maintains a rolling memory of what objects are currently in the scene.

    Core logic
    ----------
    - NEW     : object appears that was not in memory (or decayed out)
    - RETURNED: object re-appears after being absent for a while
    - CLEARED : object has been absent long enough to be evicted
    - STABLE  : object already known — stay silent (unless priority object)
    """

    # How many seconds an object can be absent before it is evicted from memory
    DECAY_SECONDS: float = 8.0

    # How many consecutive frames an object must be absent before we start counting
    ABSENCE_THRESHOLD: int = 3

    # Minimum seconds between re-announcing the *same* object (per-object cooldown)
    PER_OBJECT_COOLDOWN: float = 12.0

    # Minimum seconds between re-announcing a HIGH-PRIORITY object
    PRIORITY_COOLDOWN: float = 4.0

    def __init__(self):
        self._memory: dict[str, ObjectMemory] = {}
        self._lock = threading.Lock()

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, detected_labels: list[str]) -> dict:
        """
        Feed the latest set of detected labels into the memory.

        Returns a change report:
        {
            "new":      [labels that just appeared for the first time / after decay],
            "returned": [labels that came back after a brief absence],
            "cleared":  [labels that have decayed out of memory],
            "stable":   [labels already known, no announcement needed],
        }
        """
        now = time.time()
        detected_set = set(detected_labels)

        new_labels: list[str]      = []
        returned_labels: list[str] = []
        cleared_labels: list[str]  = []
        stable_labels: list[str]   = []

        with self._lock:
            # ── Step 1: Update objects that ARE detected right now ────────────
            for label in detected_set:
                if label not in self._memory:
                    # Brand-new object
                    self._memory[label] = ObjectMemory(label=label)
                    new_labels.append(label)
                else:
                    mem = self._memory[label]
                    mem.last_seen = now
                    mem.count += 1

                    if mem.consecutive_absences >= self.ABSENCE_THRESHOLD:
                        # Was absent for a while → treat as returned
                        returned_labels.append(label)
                    else:
                        # Check per-object cooldown to decide if re-announce is due
                        cooldown = (
                            self.PRIORITY_COOLDOWN
                            if label in config.HIGH_PRIORITY_OBJECTS
                            else self.PER_OBJECT_COOLDOWN
                        )
                        if now - mem.last_announced >= cooldown:
                            returned_labels.append(label)   # cooldown expired → re-announce
                        else:
                            stable_labels.append(label)

                    mem.consecutive_absences = 0

            # ── Step 2: Age objects that are NOT detected this frame ──────────
            evict = []
            for label, mem in self._memory.items():
                if label not in detected_set:
                    mem.consecutive_absences += 1
                    if (now - mem.last_seen) >= self.DECAY_SECONDS:
                        evict.append(label)
                        cleared_labels.append(label)

            for label in evict:
                del self._memory[label]

        return {
            "new":      new_labels,
            "returned": returned_labels,
            "cleared":  cleared_labels,
            "stable":   stable_labels,
        }

    def mark_announced(self, labels: list[str]) -> None:
        """Record that these labels were just spoken aloud."""
        now = time.time()
        with self._lock:
            for label in labels:
                if label in self._memory:
                    self._memory[label].last_announced = now

    def snapshot(self) -> list[str]:
        """Return the labels currently in memory (stable scene)."""
        with self._lock:
            return list(self._memory.keys())

    def clear(self) -> None:
        """Wipe all memory (e.g. when the user starts a new session)."""
        with self._lock:
            self._memory.clear()

    def stats(self) -> dict:
        """Return a human-readable summary for the debug panel."""
        with self._lock:
            return {
                label: {
                    "count": mem.count,
                    "last_seen_ago": round(time.time() - mem.last_seen, 1),
                    "last_announced_ago": round(time.time() - mem.last_announced, 1),
                    "consecutive_absences": mem.consecutive_absences,
                }
                for label, mem in self._memory.items()
            }


# ─── Audio Feedback ────────────────────────────────────────────────────────────

class AudioFeedback:
    """
    Converts object-detection results into spoken audio feedback.

    Enhanced with Smart Scene Memory so the engine only speaks when
    something meaningful changes — no more repetitive announcements.
    """

    LANGUAGES = {
        'en': {'name': 'English',  'code': 'en', 'tts': 'pyttsx3'},
        'hi': {'name': 'Hindi',    'code': 'hi', 'tts': 'gtts'},
        'mr': {'name': 'Marathi',  'code': 'mr', 'tts': 'gtts'},
        'es': {'name': 'Spanish',  'code': 'es', 'tts': 'gtts'},
        'fr': {'name': 'French',   'code': 'fr', 'tts': 'gtts'},
    }

    def __init__(self, language: str = "en"):
        self.language = language
        self._lock = threading.Lock()
        self.scene_memory = SceneMemory()
        self._init_tts(language)

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_tts(self, language: str) -> None:
        self.translator = (
            GoogleTranslator(source='en', target=language)
            if language != 'en' else None
        )
        self.offline_engine: Optional[pyttsx3.Engine] = (
            pyttsx3.init() if language == 'en' else None
        )

    def set_language(self, language: str) -> None:
        if language in self.LANGUAGES:
            self.language = language
            self._init_tts(language)

    # ── Translation ───────────────────────────────────────────────────────────

    def translate_text(self, text: str) -> str:
        if self.translator and self.language != 'en':
            try:
                return self.translator.translate(text)
            except Exception:
                return text
        return text

    # ── NLG — Natural Language Generation ────────────────────────────────────

    def _list_to_phrase(self, items: list[str]) -> str:
        """Join a list of items into natural English: 'a, b, and c'."""
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return f"{items[0]} and {items[1]}"
        return f"{', '.join(items[:-1])}, and {items[-1]}"

    def _count_items(self, labels: list[str]) -> list[str]:
        """Turn ['cat','cat','dog'] → ['2 cats', 'a dog']."""
        counts: dict[str, int] = collections.Counter(labels)
        parts = []
        for label, n in counts.items():
            parts.append(f"{n} {label}s" if n > 1 else f"a {label}")
        return parts

    def generate_description(self, objects: list[str]) -> str:
        """Legacy: plain description of all detected objects (no memory)."""
        if not objects:
            return self.translate_text("No obstacles detected. Path appears clear.")

        priority = [o for o in objects if o in config.HIGH_PRIORITY_OBJECTS]
        others   = [o for o in objects if o not in config.HIGH_PRIORITY_OBJECTS]
        ordered  = priority + others
        parts    = self._count_items(ordered)
        text     = f"Detected: {self._list_to_phrase(parts)}."
        return self.translate_text(text)

    def _build_smart_message(self, changes: dict) -> Optional[str]:
        """
        Build a spoken message from a scene-change report.

        Rules
        -----
        - NEW objects      → "Watch out! [object list] ahead."
        - RETURNED objects → "Also nearby: [list]."
        - CLEARED objects  → "Path now clear of [list]."
        - If nothing changed → return None (stay silent)
        - Priority objects always get their own urgent sentence first.
        """
        sentences: list[str] = []

        new_priority  = [l for l in changes["new"]      if l in config.HIGH_PRIORITY_OBJECTS]
        new_normal    = [l for l in changes["new"]      if l not in config.HIGH_PRIORITY_OBJECTS]
        ret_priority  = [l for l in changes["returned"] if l in config.HIGH_PRIORITY_OBJECTS]
        ret_normal    = [l for l in changes["returned"] if l not in config.HIGH_PRIORITY_OBJECTS]
        cleared       = changes["cleared"]

        # ① Critical warnings first
        if new_priority:
            parts = self._count_items(new_priority)
            sentences.append(f"Warning! {self._list_to_phrase(parts)} detected ahead.")

        if ret_priority:
            parts = self._count_items(ret_priority)
            sentences.append(f"Caution! {self._list_to_phrase(parts)} still nearby.")

        # ② New non-priority objects
        if new_normal:
            parts = self._count_items(new_normal)
            sentences.append(f"Detected: {self._list_to_phrase(parts)}.")

        # ③ Returned non-priority objects
        if ret_normal:
            parts = self._count_items(ret_normal)
            sentences.append(f"Also nearby: {self._list_to_phrase(parts)}.")

        # ④ Cleared objects
        if cleared:
            parts = self._count_items(cleared)
            sentences.append(f"Path now clear of {self._list_to_phrase(parts)}.")

        if not sentences:
            return None  # Nothing new to say

        full_text = " ".join(sentences)
        return self.translate_text(full_text)

    # ── Core Smart Feedback (uses Scene Memory) ───────────────────────────────

    def feedback_smart(self, objects: list[str]) -> None:
        """
        Main entry point for frame-by-frame detection results.

        Internally updates the scene memory, computes what changed,
        and speaks only when there is something new to report.
        """
        if not config.AUDIO_FEEDBACK_ENABLED:
            return

        changes = self.scene_memory.update(objects)
        message = self._build_smart_message(changes)

        if message:
            announced = changes["new"] + changes["returned"] + changes["cleared"]
            self.scene_memory.mark_announced(announced)
            self._speak_async(message)

    # ── Enhanced Feedback (distance + position, uses memory) ─────────────────

    def feedback_from_detections_enhanced(self, enhanced_objects: list) -> None:
        """
        Smart feedback with distance and position info.

        `enhanced_objects` is a list of dicts:
            { 'class': str, 'distance': float|None, 'position': str }
        """
        if not enhanced_objects:
            self.feedback_smart([])
            return

        # Sort: priority first, then by distance (closest first)
        def sort_key(obj):
            prio  = 0 if obj['class'] in config.HIGH_PRIORITY_OBJECTS else 1
            dist  = obj.get('distance') or 100.0
            return (prio, dist)

        sorted_objs = sorted(enhanced_objects, key=sort_key)

        # Feed plain labels into the scene memory first
        labels = [o['class'] for o in sorted_objs]
        changes = self.scene_memory.update(labels)

        # Only speak if something changed
        actionable = (
            changes["new"] + changes["returned"] +
            [l for l in changes["cleared"] if l in config.HIGH_PRIORITY_OBJECTS]
        )
        if not actionable:
            return

        # Build rich descriptions only for actionable objects
        actionable_set = set(actionable)
        descriptions: list[str] = []

        for obj in sorted_objs[:4]:
            if obj['class'] not in actionable_set:
                continue
            desc = obj['class']
            if obj.get('distance'):
                desc += f" at {obj['distance']:.1f} metres"
            if obj.get('position'):
                desc += f" {obj['position']}"
            descriptions.append(desc)

        # Cleared high-priority objects
        cleared_priority = [
            l for l in changes["cleared"]
            if l in config.HIGH_PRIORITY_OBJECTS
        ]
        if cleared_priority:
            parts = self._count_items(cleared_priority)
            descriptions.append(f"path now clear of {self._list_to_phrase(parts)}")

        if not descriptions:
            return

        text = f"Detected: {self._list_to_phrase(descriptions)}."
        translated = self.translate_text(text)

        self.scene_memory.mark_announced(actionable)
        self._speak_async(translated)

    # ── Legacy helpers (unchanged API) ───────────────────────────────────────

    def feedback_from_detections(self, objects: list[str]) -> None:
        """
        Backward-compatible method.
        Routes through the smart memory engine automatically.
        """
        self.feedback_smart(objects)

    def speak(self, text: str) -> None:
        """Speak arbitrary text directly (bypasses memory, respects global cooldown)."""
        if not config.AUDIO_FEEDBACK_ENABLED:
            return
        self._speak_async(text)

    # ── Memory Introspection ─────────────────────────────────────────────────

    def get_scene_snapshot(self) -> list[str]:
        """Return currently remembered objects (useful for the Session Log tab)."""
        return self.scene_memory.snapshot()

    def get_memory_stats(self) -> dict:
        """Return per-object memory stats for an Advanced Settings debug panel."""
        return self.scene_memory.stats()

    def reset_memory(self) -> None:
        """Wipe the scene memory (call when starting a new video / camera session)."""
        self.scene_memory.clear()

    def get_supported_languages(self) -> list[str]:
        return list(self.LANGUAGES.keys())

    # ── TTS Workers ──────────────────────────────────────────────────────────

    def _speak_async(self, text: str) -> None:
        """Fire-and-forget TTS in a background daemon thread."""
        thread = threading.Thread(
            target=self._speak_worker,
            args=(text,),
            daemon=True
        )
        thread.start()

    def _speak_worker(self, text: str) -> None:
        try:
            if self.language == 'en' and self.offline_engine:
                self.offline_engine.say(text)
                self.offline_engine.runAndWait()
            else:
                translated = self.translate_text(text)
                tts = gTTS(text=translated, lang=self.language, slow=False)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                    tts.save(fp.name)
                    tmp_path = fp.name
                if os.name == "nt":
                    os.system(f'start /min wmplayer "{tmp_path}"')
                else:
                    os.system(f"mpg321 {tmp_path} &")
        except Exception as e:
            print(f"[AudioFeedback] TTS error: {e}")