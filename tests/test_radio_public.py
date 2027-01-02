"""Radio, public data: reading what the sources send (real excerpts in tests/data/radio_public.json), keeping it, and the views."""

import io
import json
import re
import tarfile
import wave
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from tests.test_radio import NOW, live, page  # noqa: F401  (page is a fixture)

from jbvbs.catalogues.client import CatalogueError, Client, OfflineMiss, Reply, TransportError
from jbvbs.core.settings import Settings
from jbvbs.radio import callisto, hydrogen, online, pulsars

REAL = json.loads((Path(__file__).parent / "data" / "radio_public.json").read_text(encoding="utf-8"))
BURST = "GLASGOW_20240514_164500_01.fit.gz"


def synthetic_recording(path):
    """SYNTHETIC, not astronomical data: a flat noise floor with one bright block, in the layout of an e-CALLISTO file."""
    from astropy.io import fits

    data = np.random.default_rng(0).integers(100, 110, (200, 3600)).astype(np.uint8)
    data[:, 400:500] += 90
    h = fits.PrimaryHDU(data)
    h.header.update({"DATE-OBS": "2024/05/14", "TIME-OBS": "16:45:00.550", "CDELT1": 0.25, "INSTRUME": "SYNTHETIC", "FRQFILE": "x"})
    f = np.linspace(80.8, 45, 200)
    t = fits.BinTableHDU.from_columns([fits.Column("TIME", "3600D", array=[np.arange(3600) / 4]), fits.Column("FREQUENCY", "200D", array=[f])])
    fits.HDUList([h, t]).writeto(path)
    return path


def package():
    box = io.BytesIO()
    with tarfile.open(fileobj=box, mode="w:gz") as t:
        body = REAL["psrcat"].encode("latin-1")
        entry = tarfile.TarInfo("psrcat_tar/psrcat.db")
        entry.size = len(body)
        t.addfile(entry, io.BytesIO(body))
    return box.getvalue()


class Net:
    """Answers with the real excerpts, and remembers what was asked."""

    def __init__(self, folder):
        self.asked, self.down = [], False
        self.recording = synthetic_recording(folder / "synthetic.fit.gz").read_bytes()

    def __call__(self, url, params, part=""):
        self.asked.append((url, dict(params), part))
        if self.down:
            raise TransportError("no connection")
        return self.answer(url, part)

    def answer(self, url, part):
        ok = lambda b, status=200: Reply(status, "", None, b if isinstance(b, bytes) else b.encode("latin-1", "replace"))  # noqa: E731
        if url.endswith("psrcat_pkg.tar.gz"):
            return ok(package())
        if url.endswith("list.php"):
            return ok(REAL["epn_index"])
        if "/epndb/json/" in url:
            return ok(REAL["epn_shape"])
        if "BurstLists" in url:
            return ok(REAL["bursts"]) if url.endswith("2024_05.txt") else ok("", 404)
        if url.endswith("/2024/05/14/"):
            return ok(REAL["day"])
        if url.endswith(".fit.gz"):
            return ok(self.recording)
        if "Npix" in url:
            return self.hydrogen(url, part)
        return ok("", 404)

    def hydrogen(self, url, part):
        """The real spectrum towards Cygnus, cut into the parts the server sends."""
        tile = int(re.search(r"_(\d+)\.fits", url)[1])
        v = hydrogen.speeds(tile)
        values = np.interp(v, REAL["cygnus"]["v"], REAL["cygnus"]["k"]).astype(">f4")
        out = b""
        for i, (a, b) in enumerate(re.findall(r"(\d+)-(\d+)", part)):
            out += f"\r\n--cut\r\nContent-type: application/fits\r\nContent-range: bytes {a}-{b}/4201920\r\n\r\n".encode() + values[i : i + 1].tobytes()
        return Reply(206, "", None, out + b"\r\n--cut--\r\n")


@pytest.fixture
def net(monkeypatch, tmp_path):
    from jbvbs.catalogues import client

    n = Net(tmp_path)
    monkeypatch.setattr(client, "http_transport", lambda *_: n)
    monkeypatch.setattr(client, "MIN_INTERVAL_S", 0)
    monkeypatch.setattr(client, "RETRY_WAIT_S", 0)
    monkeypatch.setattr(online, "now", lambda: NOW)
    return n


def a_client(on=True, **kw):
    cfg = Settings()
    cfg.online_enabled = on
    return Client(None, cfg, sleep=lambda _s: None, **kw)


# ---- solar bursts --------------------------------------------------------------------------------------------
def test_burst_list_and_names_of_recordings():
    rows = online.read_bursts(REAL["bursts"].encode())
    big = next(b for b in rows if b[3] == "VI" and b[0] == "20240514" and b[1] > 16)
    assert big[1:3] == [16 + 46 / 60, 16 + 57 / 60] and "GLASGOW" in big[4] and len(big[4]) == 29
    assert all(not s.startswith("(") for b in rows for s in b[4]) and not any(b[0] == "20201031" for b in rows)
    names = online.read_names(REAL["day"].encode())
    assert BURST in names and all(online.NAME.match(n) for n in names)
    assert online.NAME.match("GERMANY-DLR_20240514_164500_63.fit.gz")["station"] == "GERMANY-DLR"
    assert callisto.start_of(BURST) == pytest.approx(2460444.5 + 16.75 / 24)
    assert "in a group" in callisto.kind_words("IIIG/2") and "shock" in callisto.kind_words("II?")


def test_reads_a_recording(tmp_path):
    r = callisto.read(synthetic_recording(tmp_path / "x.fit.gz"))
    assert r.station == "SYNTHETIC" and r.power.shape == (200, 3600) and r.mhz[0] == 45 and np.all(np.diff(r.mhz) > 0)
    assert (r.end - r.start) * 1440 == pytest.approx(15) and r.start == pytest.approx(callisto.start_of(BURST), abs=1e-5)
    c = r.cleaned()
    assert abs(np.median(c)) < 1 and c[:, 420].mean() > 80
    values, low, high = r.even()
    assert values.shape == (200, 3600) and low < 45 < 80.8 < high
    (tmp_path / "bad.fit.gz").write_bytes(b"\x1f\x8bnonsense")
    with pytest.raises(online.JbvbsError):
        callisto.read(tmp_path / "bad.fit.gz")


# ---- hydrogen ------------------------------------------------------------------------------------------------
def test_sky_is_cut_as_astropy_does():
    """The header of a real tile says where its spots lie. This is that header, for tile 10."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.crpix, w.wcs.cd = [-255.5, 768.5], [[-0.0439453125, -0.0439453125], [0.0439453125, -0.0439453125]]
    w.wcs.ctype, w.wcs.crval = ["RA---HPX", "DEC--HPX"], [0, 0]
    w.wcs.set_pv([(2, 1, 4), (2, 2, 3)])
    px, py = np.array([0, 10, 116, 200, 255]), np.array([255, 20, 129, 60, 3])
    ra, dec = w.wcs_pix2world(px, py, 0)
    t, x, y = hydrogen.cell(ra, dec, 2, 256)
    assert set(t) == {10} and list(255 - x) == list(py) and list(y) == list(px)


def test_every_direction_has_a_spot():
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(-360, 720, 20000), np.degrees(np.arcsin(rng.uniform(-1, 1, 20000)))
    t, x, y = hydrogen.cell(np.append(lon, [0, 0, 359.9999999]), np.append(lat, [90, -90, 0]), 2, 256)
    assert t.min() == 0 and t.max() == 191 and x.min() >= 0 and x.max() <= 255 and y.min() >= 0 and y.max() <= 255
    n = np.bincount(t[:-3], minlength=192)
    assert n.min() > 60 and n.max() < 160  # all tiles are equally large


def test_galactic_places_and_the_map():
    lon, lat = hydrogen.galactic(266.4051, -28.9362)
    assert abs((lon + 180) % 360 - 180) < 0.01 and abs(lat) < 0.01  # the centre
    for a, b in ((0, 0), (100, 40), (200, -70), (350, 85), (179.9, 3)):
        x, y = hydrogen.to_map(a, b)
        assert x * x + y * y <= 1
        back = hydrogen.from_map(np.array(x), np.array(y))
        assert float(back[0]) == pytest.approx(a, abs=1e-6) and float(back[1]) == pytest.approx(b, abs=1e-6)
        assert hydrogen.galactic(*hydrogen.equatorial(a, b)) == pytest.approx((a, b), abs=1e-6)
    assert hydrogen.to_map(90, 0)[0] < 0  # longitude grows to the left
    sheet = np.arange(29 * 4 * 27 * 4, dtype=np.float32).reshape(29 * 4, 27 * 4)
    m = hydrogen.sky_map(sheet, 200)
    assert m.shape == (100, 200) and np.isnan(m[0, 0]) and np.isfinite(m[50, 100])


def test_hydrogen_of_one_spot(app_home, net):
    c = a_client()
    ra, dec = hydrogen.equatorial(80, 0)
    s = hydrogen.spectrum(c, ra, dec)
    assert len(net.asked) == 23 and all(p.startswith("bytes=") and p.count(",") == 15 for _, _, p in net.asked)
    assert s.speed[0] < -200 and s.speed[-1] > 200 and np.median(np.diff(s.speed)) == pytest.approx(1.152, abs=0.01)
    assert s.total == pytest.approx(REAL["cygnus_column"], rel=0.05)  # the survey's own map of the amount, a separate file
    assert [round(v) for v, _ in s.peaks()] == [8, -45, -68]
    assert s.fetched == NOW
    asked = len(net.asked)
    assert hydrogen.spectrum(a_client(False), ra, dec).total == pytest.approx(s.total) and len(net.asked) == asked  # kept
    with pytest.raises(OfflineMiss):
        hydrogen.spectrum(a_client(False), 10, 10)


def test_parts_of_a_file():
    whole = bytearray(4201920)
    whole[5760:5764] = np.array([2.5], ">f4").tobytes()
    assert hydrogen.read_part(bytes(whole), [5760, 5764])[0] == 2.5  # a server that sends all of it
    with pytest.raises(ValueError):
        hydrogen.read_part(b"--x\r\nContent-Range: bytes 0-3/9\r\n\r\nab", [0])


# ---- pulsars -------------------------------------------------------------------------------------------------
def test_catalogue_as_published():
    d = pulsars.read_package(package())
    rows = {p.j: p for p in pulsars.pulsars(d)}
    assert d["version"] == "2.9.0" and len(rows) == 4
    p = rows["J0332+5434"]
    assert p.period == pytest.approx(0.7145196997) and p.dm == 26.7641 and p.distance == 1.68 and p.s400 == 1500 and p.width == 6.6
    assert p.ra == pytest.approx(53.24754, abs=1e-4) and p.dec == pytest.approx(54.5787, abs=1e-4) and p.slowing == pytest.approx(2.048e-15, rel=0.01)
    assert rows["J1748-2446ad"].rate == pytest.approx(716.36, abs=0.01)
    assert [p.j for p in pulsars.search(list(rows.values()), "crab")] == ["J0534+2200"]
    assert pulsars.search(list(rows.values()), "PSR b0329")[0].j == "J0332+5434" and not pulsars.search(list(rows.values()), "zzz")
    assert pulsars.angle("-00:30", False) == -0.5 and pulsars.angle("17:45", True) == 266.25 and pulsars.angle("?", True) is None
    for bad in (b"", b"<html>", package()[:200]):
        with pytest.raises(ValueError):
            pulsars.read_package(bad)


def test_pulse_shapes():
    index = pulsars.read_index(REAL["epn_index"].encode())
    assert len(index["J0332+5434"]) == 28 and index["J0332+5434"][0] == ["phs+15/J0332+5434/B0329+54_L32659_LBA.prof.epn", 38.0737, "phs+15"]
    assert pulsars.best_shape(index["J0332+5434"])[1] == 1400 and pulsars.best_shape([]) is None
    s = pulsars.read_shape(REAL["epn_shape"].encode())
    assert max(s["y"]) == 1 and s["mhz"] == 1408 and "Gould" in s["ref"]["authors"]
    with pytest.raises(ValueError):
        pulsars.read_shape(b'{"hdr": {}, "series": {"I": 0.0}}')


@pytest.mark.parametrize("period", [0.00139595, 0.0333924, 0.7145197, 5.0, 75.9])
def test_sound_has_the_real_rate(period):
    shape = json.loads(json.dumps(pulsars.read_shape(REAL["epn_shape"].encode())))["y"]
    for s in (pulsars.sound(period), pulsars.sound(period, shape), pulsars.sound(period, width=period / 50)):
        turns = len(s) / pulsars.RATE / period
        assert abs(turns / round(turns) - 1) < 1e-4 and np.abs(s).max() <= 1  # whole turns, so it repeats without a seam
        n = round(turns)
        folded = np.zeros(50)
        np.add.at(folded, (np.arange(len(s)) * (n / len(s)) % 1 * 50).astype(int) % 50, s**2 if 1 / period < pulsars.TONE else s)
        assert folded.max() > 3 * abs(np.median(folded))  # one pulse in each turn
    with wave.open(io.BytesIO(pulsars.wav(s))) as w:
        assert w.getframerate() == pulsars.RATE and w.getnframes() == len(s)
    with pytest.raises(ValueError):
        pulsars.sound(0)


# ---- keeping it ----------------------------------------------------------------------------------------------
def test_kept_with_its_age_and_never_asked_when_switched_off(app_home, net, monkeypatch):
    off = a_client(False)
    for ask in (lambda c: online.bursts(c, 2024, 5), lambda c: online.recordings(c, date(2024, 5, 14)), lambda c: online.recording(c, BURST), online.catalogue, online.shapes):
        with pytest.raises(OfflineMiss):
            ask(off)
    assert not net.asked
    c = a_client()
    assert len(online.bursts(c, 2024, 5).data) > 10 and online.bursts(c, 2024, 6).data == []  # a month without a list
    assert online.recordings(c, date(2024, 5, 14)).fetched == NOW and online.recording(c, BURST).name == BURST
    asked = len(net.asked)
    assert online.recording(off, BURST).exists() and online.bursts(off, 2024, 5).problem == ""
    assert len(net.asked) == asked
    monkeypatch.setattr(online, "now", lambda: NOW + 400)
    late = online.bursts(off, 2024, 5)
    assert late.fetched == NOW and "switched off" in late.problem  # old, and it says so
    net.down = True
    with pytest.raises(CatalogueError):
        online.recordings(a_client(), date(2024, 5, 15))
    with pytest.raises(online.JbvbsError):
        online.recording(a_client(), "../../x.fit.gz")
    sent = json.dumps([(u, p) for u, p, _ in net.asked])
    assert "51.5" not in sent and "lat" not in sent.lower().replace("latest", "")


def test_only_the_newest_recordings_are_kept(app_home, net, monkeypatch):
    monkeypatch.setattr(online, "KEEP_RECORDINGS", 2)
    import os

    for i, t in enumerate(("160000", "161500", "163000")):
        p = online.recording(a_client(), f"GLASGOW_20240514_{t}_01.fit.gz")
        os.utime(p, (1000 + i, 1000 + i))
    online.recording(a_client(), BURST)
    assert len(list(online.folder("callisto").glob("*"))) == 2


# ---- the views -----------------------------------------------------------------------------------------------
def show(page, key):  # noqa: F811
    from jbvbs.ui.radio import CHIPS

    page.chips.set_chips([(k, t, None) for k, t in CHIPS], key)
    page.show_view(key)


def test_views_ask_nothing_when_switched_off(page, net):  # noqa: F811
    live(page)
    for key, view in (("sun", page.bursts), ("gas", page.hydrogen), ("pulsars", page.pulsars)):
        show(page, key)
        page.settle(lambda v=view: not v.busy)
    page.pulsars.fetch()
    page.settle(lambda: not page.pulsars.busy)
    assert not net.asked and "switched off" in page.pulsars.message.text.text()


def test_solar_bursts(page, net):  # noqa: F811
    page.ctx.settings.online_enabled = True
    live(page)
    page.system.pick("utc")
    show(page, "sun")
    b = page.bursts
    page.settle(lambda: not b.busy)
    assert b.day == date(2026, 12, 27) and "no list" in b.list_note.text() and not b.show_button.isEnabled()
    b.show_example()
    page.settle(lambda: b.recording is not None)
    assert b.station.currentData() == "GLASGOW" and b.time.currentData() == BURST
    assert any("type VI:" in w.text() for w in b.facts.findChildren(type(b.credit)))
    assert b.picture.values.shape == (200, 3600) and len(b.picture.marks) >= 3
    b.field.setText("yesterday")
    b._typed()
    assert "Enter a day" in b.message.text.text()
    b.picture.zoom(0.5)
    a, z = b.picture.plot.getViewBox().viewRange()[0]
    assert z - a == pytest.approx(450, rel=0.01)


def test_hydrogen_view(page, net):  # noqa: F811
    page.ctx.settings.online_enabled = True
    live(page)
    show(page, "gas")
    h = page.hydrogen
    page.settle(lambda: not h.busy)  # the map itself is not among the excerpts: the page says so and offers to try again
    assert h.message.isVisible()
    h.show_spot(80, 0)
    page.settle(lambda: h.spectrum is not None)
    assert "moves away from us at 8 km/s" in h.answer.text() and "3 separate" in h.answer.text() and "Cygnus" in h.title.text()


def test_pulsar_view(page, net, monkeypatch):  # noqa: F811
    from jbvbs.ui import radio_public

    played = []
    monkeypatch.setattr(radio_public, "play_file", played.append)
    page.ctx.settings.online_enabled = True
    live(page)
    show(page, "pulsars")
    v = page.pulsars
    assert not v.busy and not net.asked  # 1.3 MB are fetched only on a click
    v.get.click()
    page.settle(lambda: bool(v.all))
    v.search.setText("0329")
    page.settle(lambda: len(v.model.rows) == 1)
    v.choose(v.model.rows[0])
    page.settle(lambda: v.shape is not None)
    assert v.sound_note.text() == "Generated from the catalogue, not a recording" and "Gould" in v.shape_note.text()
    v.play_button.click()
    assert played[-1].read_bytes()[:4] == b"RIFF"
    show(page, "on")
    assert played[-1] is None  # leaving the view ends the sound
