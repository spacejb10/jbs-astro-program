"""Radio, beginner's guide: what can be received with which equipment, and where in the application to go with it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtWidgets import QWidget

from . import theme
from .planetary import padded
from .widgets import KeyValues, Scroll, button, column, label, row

if TYPE_CHECKING:
    from .radio import RadioPage

KIT = (
    ("With nothing at all", "mine", "Try an example", (
        ("Look", "Solar bursts, Hydrogen map and Pulsars show what others recorded."),
        ("Learn", "Open an example under My data and try the tools on it. They work the same on your own recordings."))),
    ("With a cheap USB radio", "on", "See when meteors come", (
        ("What it is", "An RTL-SDR stick, about 30 to 40 euros, and a free program such as SDR# or SDR++. It receives from about 24 to 1700 MHz."),
        ("Meteor echoes", "The easiest to begin with. Tune to a strong transmitter that is too far away to be heard directly, in upper sideband (USB), and record the sound. A meteor makes it "
                          "ring for a moment. In Europe many use the French radar GRAVES at 143.050 MHz, tuned 1 kHz lower. Elsewhere distant FM or TV stations and beacons work. Any day will do, the hours before dawn are best."),
        ("Antenna", "The small one that comes with the stick is weak. Two rods or wires of 50 cm each, for 143 MHz, laid flat and in the open, work far better."),
        ("Milky Way", "With an amplifier and a dish or horn also the hydrogen line, see below."))),
    ("With a wire", "sun", "See bursts of the Sun", (
        ("What it is", "Two wires of 3.5 metres each, a dipole, for about 20 MHz, and a receiver for short wave. Some USB radios reach that low, others need an up-converter."),
        ("Jupiter", "Bursts between 18 and 24 MHz that sound like waves on a beach or like popping. Only at certain hours: What's on lists them."),
        ("The Sun", "Bursts that swell and fade within seconds to minutes, by day. Compare yours with the stations under Solar bursts."),
        ("Keep in mind", "Most of what you hear on short wave comes from Earth. Move away from houses if you can."))),
    ("With a small dish", "gas", "See the hydrogen of the Milky Way", (
        ("What it is", "A dish of about 1 metre, a grid antenna for Wi-Fi, or a home-made horn, with an amplifier and filter for 1420 MHz right at the antenna, and a USB radio."),
        ("Hydrogen line", "Point it at the Milky Way, for example at Cygnus, and record IQ at 1420.4 MHz for some minutes. My data averages it and turns the frequency into speed."),
        ("The Sun", "It gives a clear rise when it crosses the beam. A good first test."),
        ("Out of reach", "Pulsars need dishes of many metres, apart from a very few with much patience."))),
)  # fmt: skip


class Guide(Scroll):
    def __init__(self, page: RadioPage):
        parts: list[QWidget] = [padded(
            label("Radio astronomy works by day, through clouds and from a town. You need no equipment to begin.", "strong", wrap=True),
            label("These are starting points, not promises: what you receive depends on your surroundings, and most signals are made by people. Some countries limit what you may listen to or pass on.", "dim", wrap=True))]  # fmt: skip
        for title, view, text, facts in KIT:
            kv = KeyValues(130)
            kv.set_rows(list(facts))
            go = page.try_example if view == "mine" else (lambda v=view: page.go(v))
            parts.append(padded(label(title, "heading"), kv, row(button(text, go), None)))
        steps = KeyValues(130)
        steps.set_rows([
            ("1. Record", "Write down the time, the frequency and where the antenna pointed. Many programs put time and frequency into the name of the file."),
            ("2. Open", "My data, Open a recording. The application asks for what the file does not say."),
            ("3. Look", "Zoom into the waterfall. Straight lines are almost always transmitters."),
            ("4. Check", "Use a tool, read what else looks like it, and compare with public data of the same time."),
        ])  # fmt: skip
        parts.append(padded(label("From recording to result", "heading"), steps, row(button("Open My data", lambda: page.go("mine"), "primary"), None)))
        inner = QWidget()
        inner.setLayout(column(*parts, None, spacing=theme.S2))
        super().__init__(inner)

    def fill(self) -> None:
        """Nothing here depends on the choice of times."""
