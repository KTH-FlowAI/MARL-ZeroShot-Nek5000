"""Compile the shipped sources and exercise the actual build-script pipelines."""

import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class NekSourceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gcc"), "GCC is required to check noreturn")
    def test_archived_fail_compiles_and_links_for_each_fortran_convention(self):
        # Use the workspace because HPC systems may mount /tmp with noexec.
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            root = Path(tmp)
            for tree in ("Nek1093_dong", "nek1072"):
                source = root / tree
                source.mkdir()
                with tarfile.open(REPO_ROOT / "tmp" / (tree + ".tar.gz")) as tar:
                    prefix = tree + "/trunk/nek/jl/"
                    for member in tar:
                        if member.isfile() and member.name.startswith(prefix):
                            name = member.name[len(prefix):]
                            if "/" not in name and (name.endswith(".h") or name == "fail.c"):
                                (source / name).write_bytes(tar.extractfile(member).read())

                variants = (
                    ([], "exitt"),
                    (["-DUNDERSCORE"], "exitt_"),
                    (["-DUPCASE"], "EXITT"),
                    (["-DUPCASE", "-DUNDERSCORE"], "EXITT"),
                    (["-DNO_NEK_EXITT", "-DUNDERSCORE"], None),
                )
                for defines, symbol in variants:
                    with self.subTest(tree=tree, defines=defines):
                        stub = source / "stub.c"
                        stub.write_text(
                            "#include <stdlib.h>\n"
                            "unsigned int jl_comm_gbl_id = 0;\n"
                            "extern void jl_die(int);\n"
                            + ("void %s(void) { exit(23); }\n" % symbol if symbol else "")
                            + "int main(void) { jl_die(17); return 99; }\n"
                        )
                        executable = source / "check_fail"
                        proc = subprocess.run(
                            [
                                "gcc", "-std=c99", "-Werror",
                                "-Werror=implicit-function-declaration",
                                "-Werror=return-type", "-DPREFIX=jl_",
                                "-DFPREFIX=must_not_prefix_", *defines,
                                str(source / "fail.c"), str(stub),
                                "-o", str(executable),
                            ],
                            capture_output=True, text=True,
                        )
                        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                        proc = subprocess.run([str(executable)], capture_output=True)
                        self.assertEqual(proc.returncode, 23 if symbol else 17)


class NekBuildScriptTests(unittest.TestCase):
    def test_make_status_survives_tee(self):
        scripts = [REPO_ROOT / path for path in (
            "data/dependencies/naca0012/makenek",
            "data/dependencies/naca0012_nes70/makenek",
            "data/dependencies/naca4412/compile-script",
            "data/dependencies/naca4412_bewley/compile-script",
            "data/dependencies/naca4412_nes70/compile-script",
            "tmp/naca4412_200k_compile/compile-script",
        )]
        with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
            root = Path(tmp)
            for tree in ("Nek1093_dong", "nek1072"):
                script = root / (tree + "-makenek")
                with tarfile.open(REPO_ROOT / "tmp" / (tree + ".tar.gz")) as tar:
                    script.write_bytes(tar.extractfile(tree + "/trunk/nek/makenek").read())
                scripts.append(script)
            source = root / "source"
            source.mkdir()
            (source / "makenek.inc").write_text(":\n")
            fake_make = root / "make"
            fake_make.write_text('#!/bin/bash\necho simulated-make\nexit "$MAKE_STATUS"\n')
            fake_make.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])

            for script in scripts:
                for status in (0, 7):
                    with self.subTest(script=script, status=status):
                        env["MAKE_STATUS"] = str(status)
                        proc = subprocess.run(
                            ["bash", str(script), "naca_wing", str(source)],
                            cwd=root, env=env, capture_output=True, text=True,
                        )
                        self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
                        self.assertEqual((root / "compiler.out").read_text(), "simulated-make\n")


if __name__ == "__main__":
    unittest.main()
