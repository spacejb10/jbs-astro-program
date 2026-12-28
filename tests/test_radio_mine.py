"""Radio, my data. Two real recordings (tests/data: a meteor echo by AF8A, hydrogen spectra by CAMRAS, both CC BY 4.0). Everything called
SYNTHETIC here is made up for the test and is not a measurement."""

import hashlib
import json
import struct
import tarfile
import tracemalloc
import wave
from pathlib import Path

import numpy as np
import pytest
from test_radio import live, page  # noqa: F401  (page is a fixture)
from test_radio_public import net, synthetic_recording  # noqa: F401  (net is a fixture)

from jbvbs.core.errors import JbvbsError
from jbvbs.radio import detect, examples, results
from jbvbs.radio import recording as rec

DATA = Path(__file__).parent / "data"
METEOR, HYDROGEN = DATA / "radio_meteor_250811_070600.wav", DATA / "radio_hydrogen_dwingeloo.csv"
RNG = np.random.default_rng(5)


@pytest.fixture(autouse=True)
def same_noise():
    """Every test gets the same noise, whichever others ran before it. Pure noise gives a false echo about once in 6 hours (2 in 11.7 hours,
    measured), and the noise of seed 5 happens to hold one of them, so it is not that one."""
    global RNG
    RNG = np.random.default_rng(6)


def synthetic_wav(path, a, rate, channels=1):
    """SYNTHETIC"""
    with wave.open(str(path), "wb") as w:
        w.setparams((channels, 2, rate, 0, "NONE", ""))
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def synthetic_iq(path, rate=240000, seconds=2.0, centre=1420.0e6, tone=30000.0):
    """SYNTHETIC noise with one steady tone, as SigMF."""
    n = int(rate * seconds)
    z = (RNG.normal(size=n) + 1j * RNG.normal(size=n)) * 0.05 + 0.1 * np.exp(2j * np.pi * tone / rate * np.arange(n))
    np.stack([z.real, z.imag], 1).astype("<f4").tofile(path.with_suffix(".sigmf-data"))
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": rate, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": centre, "core:datetime": "2025-08-12T22:30:00.000Z"}], "annotations": []}  # fmt: skip
    path.with_suffix(".sigmf-meta").write_text(json.dumps(meta), encoding="utf-8")
    return path.with_suffix(".sigmf-meta")


# ---- opening ---------------------------------------------------------------------------------------------------
def test_opens_a_real_wav_and_asks_for_the_rest():
    before = hashlib.sha256(METEOR.read_bytes()).hexdigest()
    r = rec.open_file(METEOR)
    assert r.facts.kind == rec.AUDIO and r.facts.rate == 12000 and r.seconds == pytest.approx(15, abs=0.01)
    assert r.facts.start is None and r.facts.centre is None and r.missing() == ["centre", "start", "place"]
    assert results.utc(r.hints["start"]) == "2025-08-11T07:06:00.000Z"  # offered from the name, not used
    k = rec.look(r)
    assert k.share == 1 and k.high == 6000 and np.nanmedian(k.db[20:120]) > np.nanmedian(k.db[-60:]) + 30  # the receiver's filter ends at 3 kHz
    detect.echoes(r)
    assert hashlib.sha256(METEOR.read_bytes()).hexdigest() == before


def test_two_channels_are_never_guessed(tmp_path):
    r = rec.open_file(synthetic_wav(tmp_path / "SDRSharp_20250812_223000Z_145825000Hz_IQ.wav", RNG.normal(size=20000) * 0.1, 48000, 2))
    assert r.facts.kind == "" and r.missing()[0] == "kind" and rec.look(r) is None
    assert r.hints["centre"] == 145825000 and results.utc(r.hints["start"]) == "2025-08-12T22:30:00.000Z"
    r.facts.kind, r.facts.centre = rec.IQ, 145.825e6
    k = rec.look(r)
    assert (k.low, k.high) == (145.801e6, 145.849e6)


def test_notes_of_sdr_programs(tmp_path):
    body = np.zeros(4000, "<i2").tobytes()
    aux = struct.pack("<16H", 2025, 8, 2, 12, 22, 30, 5, 0, *[0] * 8) + struct.pack("<I", 7100000) + bytes(40)
    chunks = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, 96000, 384000, 4, 16) + b"auxi" + struct.pack("<I", len(aux)) + aux + b"data" + struct.pack("<I", 0) + body
    (tmp_path / "a.wav").write_bytes(b"RIFF" + struct.pack("<I", 0) + b"WAVE" + chunks)  # a recorder that was cut off leaves zeros as sizes
    r = rec.open_file(tmp_path / "a.wav")
    assert r.facts.kind == rec.IQ and r.facts.centre == 7.1e6 and results.utc(r.facts.start) == "2025-08-12T22:30:05.000Z" and r.count == 2000
    big = b"RF64" + b"\xff" * 4 + b"WAVE" + b"ds64" + struct.pack("<IQQQI", 28, 0, len(body), 0, 0) + chunks[: chunks.index(b"auxi")] + b"data" + b"\xff" * 4 + body
    (tmp_path / "b.wav").write_bytes(big)
    assert rec.open_file(tmp_path / "b.wav").count == 2000


@pytest.mark.parametrize(("kind", "values"), [("u1", [0, 128, 255]), ("<i2", [-32768, 0, 32767]), ("i3", None), ("<i4", [-(2**31), 0, 2**31 - 1]), ("<f4", [-1, 0, 1])])
def test_sample_kinds(tmp_path, kind, values):
    raw = bytes([0, 0, 0x80, 0, 0, 0, 0xFF, 0xFF, 0x7F]) if values is None else np.array(values, kind).tobytes()
    (tmp_path / "x").write_bytes(raw)
    r = rec.Recording(tmp_path / "x", "", rec.Facts(kind=rec.AUDIO, rate=1), count=3, dtype=kind)
    with (tmp_path / "x").open("rb") as f:
        assert rec.samples(r, f, 0, 3) == pytest.approx([-1, 0, 1], abs=0.01)


def test_sigmf(tmp_path):
    p = synthetic_iq(tmp_path / "s")
    r = rec.open_file(p)
    assert r.facts.kind == rec.IQ and r.missing() == ["place"] and r.seconds == 2 and r.facts.centre == 1420e6
    s = rec.look(r).spectrum()
    k = rec.look(r)
    assert k.hz[int(np.nanargmax(s))] == pytest.approx(1420.03e6, abs=600)  # the tone is where it was put, not mirrored
    with tarfile.open(tmp_path / "s.sigmf", "w") as t:
        for e in (".sigmf-meta", ".sigmf-data"):
            t.add(tmp_path / f"s{e}", f"s/s{e}")
    a = rec.open_file(tmp_path / "s.sigmf")
    assert a.count == r.count and np.allclose(rec.look(a).db, k.db)
    p.with_suffix(".sigmf-data").unlink()
    with pytest.raises(JbvbsError, match="two files"):
        rec.open_file(p)


def test_lists_and_tables(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("Frequency (MHz);Signal\n1420,1;1,5\n1420,2;1,7\n1420,3;1,6\n", encoding="utf-8")
    r = rec.open_file(f)
    assert r.facts.axis == "mhz" and list(r.x) == [1420.1, 1420.2, 1420.3] and r.y[1] == 1.7
    f.write_text("a,b\n1,2\n2,3\n3,5\n", encoding="utf-8")
    assert "axis" in rec.open_file(f).missing()
    f.write_text("time,power\n2025-08-12 22:30:00,1\n2025-08-12 22:30:01,2\n2025-08-12 22:30:02,3\n", encoding="utf-8")
    assert "zone" in rec.open_file(f).missing()  # a clock without a zone
    f.write_text("time,power\n2025-08-12T22:30:00Z,1\n2025-08-12T22:30:01Z,2\n2025-08-12T22:30:02Z,3\n", encoding="utf-8")
    r = rec.open_file(f)
    assert "zone" not in r.missing() and results.utc(r.facts.start).startswith("2025-08-12T22:30:00") and list(r.x) == [0, 1, 2]
    for bad in ("", "hello", "a,b\nc,d\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(JbvbsError):
            rec.open_file(f)


def test_rtl_power(tmp_path):
    """SYNTHETIC, in the layout rtl_power writes: two parts of the band, a line at 100.35 MHz."""
    out = []
    for t in range(30):
        for low in (100_000_000, 100_200_000):
            v = np.full(20, -60.0) + RNG.normal(size=20) * 0.1
            if low == 100_200_000:
                v[15] = -40
            out.append(f"2025-08-12, 22:{30 + t // 6}:{t % 6 * 10:02d}, {low}, {low + 200_000}, 10000.00, 5, " + ", ".join(f"{x:.2f}" for x in v))
    (tmp_path / "r.csv").write_text("\n".join(out) + "\n", encoding="ascii")
    r = rec.open_file(tmp_path / "r.csv")
    assert r.facts.kind == rec.GRID and "zone" in r.missing() and r.seconds == pytest.approx(300)
    k = rec.look(r)
    assert k.db.shape == (512, 30) and k.hz[int(np.nanargmax(k.spectrum()))] == pytest.approx(100.355e6, abs=6000) and np.isfinite(k.db).all()
    assert rec.look(r, 100, 150).db.shape[1] == 5
    marks = detect.interference(k)
    assert marks[0].kind == "steady" and marks[0].low < 100.355e6 < marks[0].high


def test_fits(tmp_path):
    from astropy.io import fits
    r = rec.open_file(synthetic_recording(tmp_path / "s.fit.gz"))
    assert r.facts.kind == rec.GRID and r.missing() == ["centre", "place"][1:]
    k = rec.look(r)
    assert k.low < 45e6 < 80.8e6 < k.high and any(m.kind == "broad" for m in detect.interference(k))
    h = fits.PrimaryHDU(np.arange(50.0))
    h.header.update({"CRVAL1": 1.42e9, "CDELT1": 1e4, "CRPIX1": 1, "CTYPE1": "FREQ", "CUNIT1": "Hz"})
    h.writeto(tmp_path / "one.fits")
    r = rec.open_file(tmp_path / "one.fits")
    assert r.facts.axis == "mhz" and r.x[0] == 1420 and r.x[-1] == pytest.approx(1420.49)
    fits.PrimaryHDU(np.zeros((50, 50))).writeto(tmp_path / "pic.fits")
    with pytest.raises(JbvbsError, match="Deep Sky"):
        rec.open_file(tmp_path / "pic.fits")


def test_long_files_are_read_in_pieces(tmp_path):
    rate, n = 1_000_000, 80_000_000  # 160 MB
    p = tmp_path / "long.wav"
    with p.open("wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + 2 * n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, 2 * rate, 2, 16) + b"data" + struct.pack("<I", 2 * n))
        f.truncate(44 + 2 * n)
    r = rec.open_file(p)
    tracemalloc.start()
    k = rec.look(r)
    assert r.seconds == 80 and k.db.shape[1] == 1000 and k.share < 1
    seen = sum(b.shape[0] for _, b in rec.pieces(r, 4096, 4096))
    assert seen == n // 4096 and tracemalloc.get_traced_memory()[1] < 70e6
    tracemalloc.stop()
    assert rec.look(r, wanted=lambda: False) is None


# ---- meteor echoes ---------------------------------------------------------------------------------------------
def test_finds_the_echo_that_the_observer_logged():
    """His program decoded one signal in this recording, 6.3 s after its beginning, at 1500 Hz."""
    e = detect.echoes(rec.open_file(METEOR))
    assert e.count == 1 and len(e.found) == 1
    x = e.found[0]
    assert x.at - 0.2 <= 6.3 <= x.at + x.length + 0.2 and abs(x.hz - 1500) < 1300
    low, high = e.range()
    assert low < e.hourly < high


def test_echoes_among_noise(tmp_path):
    """SYNTHETIC: ten minutes of noise with nine short tones, one click, one long tone and one that drifts."""
    rate = 8000
    n = rate * 600
    a = RNG.normal(size=n) * 0.05
    t = np.arange(n) / rate
    for i in range(9):
        w = (t > 20 + 40 * i) & (t < 20.4 + 40 * i)
        a[w] += 0.06 * np.sin(2 * np.pi * (900 + 20 * i) * t[w])
    a[rate * 400 : rate * 400 + 40] += RNG.normal(size=40) * 0.9
    w = (t > 430) & (t < 470)
    a[w] += 0.06 * np.sin(2 * np.pi * 1500 * t[w])
    w = (t > 500) & (t < 510)
    a[w] += 0.08 * np.sin(2 * np.pi * (1000 * (t[w] - 500) + 20 * (t[w] - 500) ** 2))
    e = detect.echoes(rec.open_file(synthetic_wav(tmp_path / "n.wav", a, rate)))
    kinds = [x.kind for x in e.found]
    assert e.count == 9 and kinds.count(detect.CLICK) == 1 and kinds.count(detect.DRIFT) == 1 and detect.STEADY in kinds
    assert e.hourly == pytest.approx(54, rel=0.01) and e.range()[0] < 54 < e.range()[1]
    quiet = detect.echoes(rec.open_file(synthetic_wav(tmp_path / "q.wav", RNG.normal(size=n) * 0.05, rate)))
    assert quiet.count == 0 and quiet.range()[0] == 0


@pytest.mark.parametrize("length", [40, 90, 200])
def test_a_long_tone_is_never_an_echo(tmp_path, length):
    """SYNTHETIC. It fills whole patches in which the noise is measured, so its end once passed for an echo of its own. It need not be listed."""
    rate = 8000
    t = np.arange(rate * 300) / rate
    a = RNG.normal(size=len(t)) * 0.05
    w = (t > 55) & (t < 55 + length)
    a[w] += 0.06 * np.sin(2 * np.pi * 1500 * t[w])
    e = detect.echoes(rec.open_file(synthetic_wav(tmp_path / "long.wav", a, rate)))
    assert e.count == 0 and all(x.kind == detect.STEADY for x in e.found)


# ---- hydrogen --------------------------------------------------------------------------------------------------
def test_hydrogen_near_the_centre_of_the_milky_way():
    """Real spectra of the Dwingeloo telescope. HI4PI has, beside the centre, gas from -30 to +30 km/s, and an arm in front of it at about -50."""
    r = rec.open_file(HYDROGEN)
    assert r.missing() == ["scale", "place"] and r.facts.start == pytest.approx(2460291.88547, abs=1e-4)
    r.facts.scale = "linear"
    k = rec.look(r)
    assert k.db.shape == (2000, 10) and detect.covers_hydrogen(k.hz)
    c = detect.to_lsr(r.facts.start, (52.812, 6.396), *examples.SAGITTARIUS)
    line = detect.line(k.hz, 10 ** (k.spectrum() / 10), None, c)
    assert c == pytest.approx(7.41, abs=0.05)
    assert line.peaks and all(-30 < v < 30 for v, _ in line.peaks[:2]) and line.peaks[0][1] > 8 * line.noise
    arm = (line.speed > -58) & (line.speed < -44)
    assert np.nanmean(line.excess[arm]) < -2 * line.noise  # seen as a shadow against the bright centre


def test_speed_correction_as_astropy():
    import astropy.units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    from jbvbs.radio.sky import unit

    with iers.conf.set_temp("auto_download", False):
        for (lat, lon), (ra, dec), jd in (((52.8, 6.4), (266.4, -29.0), 2460291.885), ((-33.9, 151.2), (83.6, 22.0), 2461000.3), ((0, -78.5), (300, 41), 2460800.9)):
            v = SkyCoord(ra, dec, unit="deg").radial_velocity_correction("barycentric", obstime=Time(jd, format="jd"), location=EarthLocation(lat=lat * u.deg, lon=lon * u.deg))
            sun = 20 * unit(270.9595, 30.0047) @ unit(ra, dec)
            assert detect.to_lsr(jd, (lat, lon), ra, dec) == pytest.approx(v.to_value(u.km / u.s) + sun, abs=0.05)


def test_average_of_a_long_recording(tmp_path):
    """SYNTHETIC noise in which a band 60 kHz wide, at -40 km/s, is 8 % stronger. With a transmitter and the receiver's own spike beside it."""
    rate, n, centre = 2_400_000, 2_400_000 * 4, 1420.4e6
    hz = np.fft.fftfreq(65536, 1 / rate) + centre
    shape = 1 + 0.08 * np.exp(-0.5 * ((hz - 1420.5953e6) / 25e3) ** 2)
    blocks = [np.fft.ifft(np.fft.fft(RNG.normal(size=65536) + 1j * RNG.normal(size=65536)) * np.sqrt(shape)) for _ in range(n // 65536)]
    z = np.concatenate(blocks) * 0.1 + 0.05
    z += 0.02 * np.exp(2j * np.pi * -500e3 / rate * np.arange(len(z)))
    p = tmp_path / "h.sigmf-data"
    np.stack([z.real, z.imag], 1).astype("<f4").tofile(p)
    r = rec.Recording(p, "", rec.Facts(kind=rec.IQ, rate=rate, centre=centre), data=p, count=len(z), dtype="<f4", channels=2)
    a = detect.average(r)
    line = detect.line(a.hz, a.power, centre)
    # four seconds are noisy: 1 % of the level for each km/s, as theory says (1.94 / steps / spectra under the root)
    assert line.noise == pytest.approx(np.sqrt(1.94 / 4 / (len(z) // 2048)), rel=0.25)
    assert len(line.peaks) == 1 and line.peaks[0][0] == pytest.approx(-40, abs=4) and line.peaks[0][1] == pytest.approx(0.08, abs=0.03)


# ---- results ---------------------------------------------------------------------------------------------------
def test_place_is_left_out_unless_wanted():
    r = rec.open_file(METEOR)
    r.facts.place, r.facts.start = (51.4769, -0.0005), r.hints["start"]
    text = results.table(r, "T", ("a", "b"), [(1, "x,y"), (0.123456789, "")])
    assert "51.4" not in text and "Place: known, left out" in text and str(METEOR.parent) not in text and '1,"x,y"' in text
    assert "51.4769, -0.0005" in results.table(r, "T", ("a",), [], with_place=True)


def test_answers_are_kept_beside_not_in_the_file(app_home, tmp_path):
    p = synthetic_wav(tmp_path / "a.wav", RNG.normal(size=5000) * 0.1, 8000)
    before = p.read_bytes()
    r = rec.open_file(p)
    assert not results.recall(r)
    r.facts.place, r.facts.start = (1.5, 2.5), 2460000.5
    results.remember(r)
    again = rec.open_file(p)
    assert results.recall(again) and again.facts == r.facts and p.read_bytes() == before


def test_one_file_out_of_an_archive():
    import zlib

    body = b"hello" * 100
    packed = zlib.compress(body)[2:-4]
    head = b"PK\3\4" + struct.pack("<HHHHHIIIHH", 20, 0, 8, 0, 0, zlib.crc32(body), len(packed), len(body), 5, 0) + b"a.wav"
    assert examples.unzip_one(head + packed + b"PK\1\2more", "a.wav") == body
    for bad in (head + packed[:-5], b"xx", (head + packed).replace(b"a.wav", b"b.wav")):
        with pytest.raises(ValueError):
            examples.unzip_one(bad, "a.wav")


# ---- the page --------------------------------------------------------------------------------------------------
def ready(page):  # noqa: F811
    page.settle(lambda: not page.mine.busy and page.mine.look is not None)


def test_page_asks_then_shows(page, tmp_path, monkeypatch):  # noqa: F811
    live(page)
    page.go("mine")
    m = page.mine
    p = synthetic_wav(tmp_path / "rec_20250812_223000Z.wav", RNG.normal(size=80000) * 0.1, 48000, 2)
    m.open(p)
    page.settle(lambda: m.recording is not None)
    assert m.form.isVisible() and not m.picture.isVisible() and set(m.form.fields) == {"kind", "centre", "start", "place"}
    m.form.take()
    assert "choose" in m.form.problem.text()
    m.form.fields["kind"].setCurrentIndex(1)
    m.form.fields["centre"].setText("145.8")
    m.form.take()
    assert "Place of the antenna" in m.form.problem.text() or "place" in m.form.problem.text()
    m.form.take(True)
    ready(page)
    assert m.picture.isVisible() and not m.form.isVisible() and m.recording.facts.kind == rec.IQ and m.recording.facts.centre == 145.8e6 and m.recording.facts.place is None
    m._read((0.2, 0.4))
    page.settle(lambda: m.look.t0 > 0.1)
    assert m.look.t1 == pytest.approx(0.4, abs=0.01) and m.look.share == 1
    m.open(p)  # not asked twice
    m.look = None
    ready(page)
    assert m.recording.facts.centre == 145.8e6


def test_page_counts_and_saves(page, tmp_path, monkeypatch):  # noqa: F811
    from jbvbs.ui import exports

    live(page)
    page.go("mine")
    m = page.mine
    m.open(METEOR)
    page.settle(lambda: m.recording is not None)
    m.form.fields["place"].setText("51.5, -0.1")
    m.form.take(True)
    ready(page)
    m.tools["meteors"].click()
    page.settle(lambda: m.result is not None)
    assert "1 possible meteor echo" in m.found_answer.text() and m.causes_title.isVisible() and not m.tools["hydrogen"].isEnabled()
    monkeypatch.setattr(exports, "ask_path", lambda _p, _t, name, suffix, _k: tmp_path / (name + suffix))
    m.save_result()
    text = next(tmp_path.glob("*.csv")).read_text(encoding="utf-8-sig")
    assert "Possible meteor echo" in text and "Aircraft" in text and "51.5" not in text
    for what in ("waterfall", "spectrum", "signal"):
        m.save_png(what)
    assert len([p for p in tmp_path.glob("*.png") if p.read_bytes()[:4] == b"\x89PNG"]) == 3
    m.tools["interference"].click()
    assert "interference" in m.found_title.text()


def test_page_finds_hydrogen_and_corrects_it(page):  # noqa: F811
    live(page)
    page.go("mine")
    m = page.mine
    m.open(HYDROGEN)
    page.settle(lambda: m.recording is not None)
    m.form.fields["scale"].setCurrentIndex(2)
    m.form.fields["place"].setText("52.812, 6.396")
    m.form.take()
    ready(page)
    m.tools["hydrogen"].click()
    page.settle(lambda: m.result is not None)
    assert "If it is hydrogen" in m.found_answer.text() and "where the antenna pointed must be known" in m.line_note.text()
    m.aim.setText("266.417, -29.008")
    m._aimed()
    assert "+7.4 km/s" in m.line_note.text()


def test_page_compares_with_public_data(page, net, tmp_path):  # noqa: F811
    page.ctx.settings.online_enabled = True
    live(page)
    page.go("mine")
    m = page.mine
    m.open(synthetic_recording(tmp_path / "mine.fit.gz"))
    page.settle(lambda: m.recording is not None)
    m.form.take(True)
    ready(page)
    m.compare()
    page.settle(lambda: m.result is not None, 60)
    assert "e-CALLISTO lists" in m.found_answer.text() and "29 stations" in m.found_answer.text() and "three days only" in m.found_answer.text()
    sent = json.dumps([(u, p) for u, p, _ in net.asked])
    assert "mine" not in sent and "51.5" not in sent


def test_guide_leads_to_the_views(page):  # noqa: F811
    live(page)
    page.go("guide")
    assert page.stack.currentWidget() is page.guide and "surroundings" in page.status.text()
    page.go("gas")
    assert page.chips.key == "gas"
