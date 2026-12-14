import subprocess
import unittest
from run import generate, encode, exe, root, tok

class Engine(unittest.TestCase):
    def test_memory_modes(self):
        ids = encode('What is the capital of France?')
        expected = generate(ids,130,10)[0]
        self.assertIn('Paris', tok.decode(expected))
        for b in [0,1,27,32,129]:
            self.assertEqual(generate(ids,b,10)[0],expected)

    def test_reject(self):
        for params in [('0','0','1'), ('0','1','49152'), ('0','8192','1','1'), ('-1','1','1')]:
            self.assertNotEqual(subprocess.run([exe,root/'weights/model.q8',*params]).returncode,0)
        self.assertNotEqual(subprocess.run([exe,root/'run.py','0','1','1']).returncode,0)

if __name__ == '__main__':
    unittest.main()
