import subprocess
import unittest

from run import encode, exe, generate, root, tok


class Engine(unittest.TestCase):
    def test_memory_modes(self):
        ids = encode("What is the capital of France?")
        for quant in ("q8", "q4"):
            self.check_quant(ids, quant)

    def check_quant(self, ids, quant):
        expected = generate(ids, 130, 10, quant)[0]
        self.assertIn("Paris", tok.decode(expected))
        for n in (2, 4):
            self.assertEqual(generate(ids, 130, 10, quant, threads=n)[0], expected)
        for b in [0, 1, 27, 32, 129]:
            self.assertEqual(generate(ids, b, 10, quant)[0], expected)

    def test_reject(self):
        for token in ["49152", "-1", "abc", ""]:
            self.assertNotEqual(
                subprocess.run(
                    [exe, root / "weights/model.q8", "0", "1", "--stdin", "1"],
                    input=token + "\n",
                    text=True,
                ).returncode,
                0,
            )
        for params in [
            ("0", "0", "1"),
            ("0", "1", "49152"),
            ("0", "8192", "2"),
            ("-1", "1", "1"),
        ]:
            self.assertNotEqual(
                subprocess.run(
                    [
                        exe,
                        root / "weights/model.q8",
                        *params[:2],
                        "--stdin",
                        *params[2:],
                    ]
                ).returncode,
                0,
            )
        self.assertNotEqual(
            subprocess.run([exe, root / "run.py", "0", "1", "--stdin", "1"]).returncode,
            0,
        )


if __name__ == "__main__":
    unittest.main()
