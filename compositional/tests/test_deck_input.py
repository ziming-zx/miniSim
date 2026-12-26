"""Public input boundary. No commercial files or validation dependencies."""

from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
import json

from compositional.input import DeckError
from core.parser import parse, read_case

BASE = Path(__file__).resolve().parents[2] / "cases/COMP_Depletion"
TEXT = (BASE / "COMP_Depletion.dat").read_text()


class DeckTests(unittest.TestCase):
    def test_silent_inputs(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "bad.dat"
            for old, new, key in (
                ("POR 0.2", "POR 0.2 0.05", "POR"),
                ("PINIT 200", "pinit 300\nPINIT 200", "PINIT"),
                ("DT_MAX 0.5", "DT_MAX 0.5\n*NONEXISTENT", "NONEXISTENT"),
            ):
                with self.subTest(key=key), self.assertRaises(DeckError) as error:
                    path.write_text(TEXT.replace(old, new), encoding="utf-8-sig")
                    read_case(path)
                row = TEXT[:TEXT.index(old)].count("\n") + new.count("\n") + 1
                info = error.exception.location
                self.assertEqual((str(path), row, key), (info["source"], info["line"], info["keyword"]))
                if key == "PINIT":
                    self.assertEqual(info["previous_line"], row-1)

    def test_widths_sections_and_values(self):
        for old, new in (
            ("fluid.json", "fluid.json ignored"),
            ("fluid.json", "fluid.json\n*FLUID fluid.json"),
            ("PERMI 5", "PERMI"),
            ("TEMPERATURE 76.85", "TEMPERATURE 76.85 90"),
            ("FEED 0", "FEED 0 1"),
            ("PINIT 200", "PINIT 200\nPINIT_K 200"),
            ("POR 0.2", "POR 0.2\n*PROPERTIES\nPOR 0.3"),
            ("*SCHEDULE", "*WELLS\n*SCHEDULE"),
            ("*INITIAL", "*UNKNOWN\n*INITIAL"),
            ("*GRID", "*GRID\nPOR 0.3"),
            ("0.2 0 1", "0.2 0 1 1"),
            ("*SWT", "COREY .2 .1 1 1 2 2\n*SWT"),
            ("P1 PROD", "P1 PROD 4 1 1 1 0.1 BHP 80\nP1 PROD"),
            ("FEED 0", "FEED 0\nSTT nan"),
            ("DT_MAX 0.5", "DT_MAX 0.5\nEVENT 1 P1 SHUT 2"),
            ("DT_MAX 0.5", "DT_MAX 0.5\nMAX_STEPS 0"),
            ("DT_MAX 0.5", "DT_MAX 0.5\nEVENT 1 P1 OPEN\nEVENT 1 P1 SHUT"),
            ("PERMJ 5", 'PERMJ "no closing quote'),
        ):
            with self.subTest(new=new), self.assertRaises(DeckError):
                parse(TEXT.replace(old, new), BASE)
        with self.assertRaisesRegex(DeckError, "empty section"):
            parse(TEXT + "\n*PHASEID\n # no value", BASE)

    def test_legal_repetitions_and_inline(self):
        text = TEXT.replace("*MODEL", "*MODEL # model\n# comment")
        text = text.replace("*FLUID\nfluid.json", '*FLUID "fluid.json"\n*PHASEID *TCMIX')
        text = text.replace("*WELLS", "*WELLS\nP2 PROD 1 1 1 1 0.1 BHP 95")
        c = parse(text + "\nEVENT 1 P1 SHUT\nEVENT 2 P1 OPEN\nEVENT 2 P1 RATE 1\n", BASE)
        self.assertEqual((len(c["wells"]), len(c["EVENTS"]), len(c["SWT"])), (2, 3, 4))

    def test_alternative_scal(self):
        a = TEXT[:TEXT.index("*SWT")]
        b = TEXT[TEXT.index("*INITIAL"):]
        corey = parse(a + "COREY .2 .1 1 1 2 2\nGAS_COREY .1 1 2 2\n" + b, BASE)
        self.assertEqual(len(corey["COREY"]), 6)
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "fluid.json").write_bytes((BASE / "fluid.json").read_bytes())
            region = dict(swc=.2, sor=.1, sgc=0, ko=1, kw=.8, kg=1,
                          no=2, nw=2, ng=2, pcow=0, pcgo=0)
            (folder / "regions.json").write_text(json.dumps([region]))
            text = a + "*SCAL_REGIONS regions.json\n*SATNUM 0\n" + b
            self.assertEqual(parse(text, folder)["satnum"].shape, (4,))
            with self.assertRaisesRegex(DeckError, "SATNUM"):
                parse(text.replace("SATNUM 0", "SATNUM 1"), folder)

    def test_black_oil_comment(self):
        case = (BASE.parent / "black_oil_depletion.dat").read_text()
        self.assertEqual(parse(case.replace("*MODEL", "*MODEL # COMPOSITIONAL"))["MODEL"], "BLACK_OIL")
