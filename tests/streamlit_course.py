"""Local Streamlit course audit. Run from the project root with python tests/streamlit_course.py."""
from pathlib import Path
import ast
import sys
import traceback
import time

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/"app"
sys.path[:0] = [str(APP),str(ROOT)]
from streamlit.testing.v1 import AppTest
from iMPACTools.learning import CHECKS

PAGES = sorted((APP/"pages").glob("[0-9]*.py"))


def home():
    return AppTest.from_file(str(APP/"Home.py"), default_timeout=300)


def check(a):
    assert not a.exception, [(e.message,e.stack_trace[-3:]) for e in a.exception]
    assert not a.error, [e.value for e in a.error]


def lesson(i):
    return f"Start {i}" if i<=11 else f"Test {i-11}" if i<=21 else f"Explore {i-21}"


def visit(a, i):
    a.switch_page("pages/"+PAGES[i-1].name).run()
    check(a)
    return a


def independent(i):
    # Each new AppTest has a separate component registry. Re-import local
    # viewer definitions inside that runtime, as on a fresh Streamlit server.
    for module in ("topography_experiment","field_viewer","catchment_viewer","soil_sampling_experiment"):
        sys.modules.pop(module,None)
    a = visit(home(), i)
    tag = lesson(i)
    print("UI",i,[t.label for t in a.tabs], [b.label for b in a.button],
          [str(w.value)[:130] for w in a.warning], flush=True)
    key = "ckpt_"+tag
    a.radio(key=key).set_value(CHECKS[tag][3]).run()
    check(a)
    assert any("Not quite" in w.value for w in a.warning)
    a.radio(key=key).set_value(CHECKS[tag][1]).run()
    check(a)
    assert any("Correct" in s.value for s in a.success)
    assert len(a.tabs)==4
    assert [a.tabs[j].label for j in (0,2,3)]==["1 · Read","3 · Test","4 · Decide"]
    assert a.tabs[1].label.startswith("2 · ")
    return a


def navigation():
    tree = ast.parse((APP/"Home.py").read_text(encoding="utf-8-sig"))
    config = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in ("LESSONS", "ROUTES")}
    catalog = {f"{group} {i}": item[0] for group, items in config["LESSONS"].items()
               for i, item in enumerate(items, 1)}
    assert list(catalog.values()) == [p.stem for p in PAGES]
    for _, _, questions in config["ROUTES"]:
        for question, tags in questions:
            assert set(tags) <= catalog.keys(), question
    for i, page in enumerate(PAGES, 1):
        tree = ast.parse(page.read_text(encoding="utf-8-sig"))
        calls = {x.func.id: x for x in ast.walk(tree)
                 if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)}
        tag = lesson(i)
        assert tag in CHECKS and catalog[tag] == page.stem
        assert ast.literal_eval(calls["lesson_header"].args[0]) == tag, page
        if i < len(PAGES):
            args = calls["finish"].args
            assert ast.literal_eval(args[0]) == tag, page
            assert ast.literal_eval(args[1]) == "pages/"+PAGES[i].name, page
        else:
            assert "render_checkpoint" in calls
    links = 0
    for path in [*APP.glob("*.py"), *PAGES]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "page_link" and node.args
                    and isinstance(node.args[0], ast.Constant)):
                target = node.args[0].value
                if target.startswith("https://"):
                    continue
                assert (APP/target).is_file(), (path, target)
                links += 1
    print("Navigation OK, static links", links, flush=True)


def audit(numbers):
    navigation()
    assert len(PAGES)==31
    check(home().run())
    failed = []
    for i in numbers:
        start=time.monotonic()
        try:
            independent(i)
            print("PASS",i,round(time.monotonic()-start,1),flush=True)
        except Exception:
            failed.append(i)
            print("FAIL",i,traceback.format_exc()[-1200:],flush=True)
    print("Failures",failed,flush=True)
    if failed:
        raise SystemExit(1)


if __name__=="__main__":
    audit([int(i) for i in sys.argv[1:]] or range(1,32))
