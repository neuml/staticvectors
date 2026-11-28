"""
Model module
"""

import unittest

from staticvectors import StaticVectors
from staticvectors.xhash import FNV


class TestModel(unittest.TestCase):
    """
    Model tests.
    """

    def testGenerate(self):
        """
        Test generating a vector for an out of vocabulary token
        """

        # Create model for testing
        model1, model2 = StaticVectors(), StaticVectors()

        # Set the dimensions for testing
        model1.config = {"dim": 100}
        model2.config = {"dim": 100}

        # Generate vectors from two different models for same token and test they are the same
        self.assertTrue((model1.generate("abc") == model2.generate("abc")).all())

        # Repeat and confirm it's still the same
        self.assertTrue((model1.generate("abc") == model2.generate("abc")).all())

        # Test a token that generated a negative seed with NumPy < 2
        self.assertEqual(model1.generate("txtai").shape, (100,))

    def testHash(self):
        """
        Test FNV-1a hashes are 32-bit
        """

        self.assertEqual(FNV()(["hello", "txtai"]).tolist(), [1335831723, 367838041])
